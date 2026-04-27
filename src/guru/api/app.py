"""Flask application factory and main entry point."""

import os
import time
import uuid
import json
from pathlib import Path
from typing import Iterator

import flask
from flask import Flask, request, jsonify, Response, send_from_directory
from flask_cors import CORS

from guru.services.brain_service import BrainService
from guru.services.chat_service import ChatService


# --- OpenAI-compatible response builders (API-layer concern) ---

def _count_tokens(text: str) -> int:
    """Rough token count."""
    return len(text.split())


def _make_chat_response(content: str, model: str, prompt_tokens: int) -> dict:
    """Build OpenAI-compatible chat completion response."""
    completion_tokens = _count_tokens(content)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _make_completion_response(content: str, model: str, prompt_tokens: int) -> dict:
    """Build legacy completion response."""
    completion_tokens = _count_tokens(content)
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "text": content,
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def create_app(db_path: str = None, model_name: str = "guru-v1") -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__, static_folder=str(Path(__file__).parent.parent.parent.parent / "static"))
    CORS(app)

    db_path = db_path or os.environ.get("BRAIN_DB_PATH", str(Path.home() / "nexus-brain"))
    model_name = model_name or os.environ.get("MODEL_NAME", "guru-v1")

    # Initialize services
    brain = BrainService(db_path=db_path)
    web_search = os.environ.get("WEB_SEARCH", "true").lower() in ("true", "1", "yes")
    chat = ChatService(brain, web_search=web_search)

    # Bootstrap identity pairs
    brain.bootstrap_identity()

    # Store services on app for access in routes
    app.brain = brain
    app.chat = chat
    app.model_name = model_name

    # --- Routes ---

    @app.route("/")
    @app.route("/chat")
    def root():
        """Serve chat UI or API info."""
        chat_html = Path(__file__).parent.parent.parent.parent / "static" / "chat.html"
        if chat_html.exists():
            return send_from_directory(str(chat_html.parent), "chat.html")
        return jsonify({"name": "Guru API", "endpoints": ["/v1/chat/completions", "/health"]})

    @app.route("/favicon.ico")
    def favicon():
        """Serve favicon."""
        favicon_path = Path(__file__).parent.parent.parent.parent / "static" / "favicon.svg"
        if favicon_path.exists():
            return send_from_directory(str(favicon_path.parent), "favicon.svg",
                                       mimetype="image/svg+xml")
        return "", 204

    @app.route("/health")
    def health():
        """Health check endpoint."""
        h = brain.health()
        return jsonify({
            "status": "ok",
            "model": model_name,
            "neurons": h.get("neuron_count", 0),
            "words": h.get("word_count", brain.word_count()),
            "death_risk": h.get("death_risk", 0),
            "rss_mb": h.get("rss_mb", 0),
            "disk_free_gb": h.get("disk_free_gb", 0),
        })

    @app.route("/v1/models")
    def list_models():
        """List available models (OpenAI-compatible)."""
        return jsonify({
            "object": "list",
            "data": [{
                "id": model_name,
                "object": "model",
                "created": 1714000000,
                "owned_by": "webmind",
                "permission": [],
                "root": model_name,
                "parent": None,
            }],
        })

    @app.route("/v1/chat/completions", methods=["POST"])
    def chat_completions():
        """Chat completions endpoint (OpenAI-compatible)."""
        data = request.get_json()
        messages = data.get("messages", [])
        model = data.get("model", model_name)
        temperature = data.get("temperature", 0.7)
        max_tokens = data.get("max_tokens", 30)
        stream = data.get("stream", False)

        message = ChatService.extract_user_message(messages)
        prompt_tokens = sum(
            ChatService.count_tokens(m["content"]) for m in messages
        )

        if stream:
            return Response(
                _stream_chat(chat, message, model, max_tokens, temperature),
                mimetype="text/event-stream",
            )

        result = chat.respond(
            message, max_tokens=max_tokens, temperature=temperature
        )
        response = _make_chat_response(result["answer"], model, prompt_tokens)
        response["guru"] = {
            "source": result["source"],
            "strategy": result["strategy"],
            "hops": result["hops"],
            "confidence": result["confidence"],
        }
        return jsonify(response)

    @app.route("/v1/completions", methods=["POST"])
    def completions():
        """Legacy completions endpoint."""
        data = request.get_json()
        prompt_text = data.get("prompt", "")
        model = data.get("model", model_name)
        temperature = data.get("temperature", 0.7)
        max_tokens = data.get("max_tokens", 30)
        stream = data.get("stream", False)

        prompt_tokens = ChatService.count_tokens(prompt_text)

        if stream:
            return Response(
                _stream_completion(chat, prompt_text, model, max_tokens, temperature),
                mimetype="text/event-stream",
            )

        result = chat.respond(
            prompt_text, max_tokens=max_tokens, temperature=temperature
        )
        return jsonify(_make_completion_response(result["answer"], model, prompt_tokens))

    @app.route("/v1/teach", methods=["POST"])
    def teach():
        """Teach the brain new knowledge."""
        data = request.get_json()
        sentences = data.get("sentences") or []
        sentence = data.get("sentence")
        confidence = data.get("confidence", 0.5)

        if sentence:
            sentences.append(sentence)
        if not sentences:
            return jsonify({"error": "Provide 'sentence' or 'sentences'"}), 400

        for s in sentences:
            brain.teach(s, confidence=confidence)

        return jsonify({"taught": len(sentences), "status": "ok"})

    @app.route("/v1/correct", methods=["POST"])
    def correct():
        """Correct a Q→A pair."""
        data = request.get_json()
        question = data.get("question", "")
        answer = data.get("answer", "")
        brain.correct(question, answer)
        return jsonify({"question": question, "status": "ok"})

    @app.route("/v1/protect", methods=["POST"])
    def protect():
        """Set a protected Q→A pair."""
        data = request.get_json()
        question = data.get("question", "")
        answer = data.get("answer", "")
        brain.protect(question, answer)
        return jsonify({"question": question, "status": "ok"})

    @app.route("/v1/forget", methods=["POST"])
    def forget():
        """Remove knowledge matching a query."""
        data = request.get_json()
        query = data.get("query", "")
        result = brain.forget(query)
        return jsonify(result)

    @app.route("/v1/prune", methods=["POST"])
    def prune():
        """Remove all knowledge containing a word or phrase."""
        data = request.get_json()
        substring = data.get("substring", "")
        result = brain.prune(substring)
        return jsonify(result)

    @app.route("/v1/tools/configure", methods=["POST"])
    def configure_tools():
        """Enable/disable tools."""
        data = request.get_json()
        chat.tools.configure(
            web_search=data.get("web_search"),
            code_eval=data.get("code_eval"),
        )
        return jsonify({
            "web_search": chat.tools.web_search.enabled,
            "code_eval": chat.tools.code_eval.enabled,
        })

    return app


# --- Streaming helpers ---

def _stream_chat(chat, message: str, model: str, max_tokens: int, temperature: float) -> Iterator[str]:
    """Stream chat response as SSE events."""
    chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    yield f"data: {json.dumps({
        'id': chat_id, 'object': 'chat.completion.chunk',
        'created': created, 'model': model,
        'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}],
    })}\n\n"

    for token in chat.generate_stream(message, max_tokens=max_tokens, temperature=temperature):
        yield f"data: {json.dumps({
            'id': chat_id, 'object': 'chat.completion.chunk',
            'created': created, 'model': model,
            'choices': [{'index': 0, 'delta': {'content': token}, 'finish_reason': None}],
        })}\n\n"
        time.sleep(0.02)

    yield f"data: {json.dumps({
        'id': chat_id, 'object': 'chat.completion.chunk',
        'created': created, 'model': model,
        'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}],
    })}\n\n"
    yield "data: [DONE]\n\n"


def _stream_completion(chat, prompt: str, model: str, max_tokens: int, temperature: float) -> Iterator[str]:
    """Stream completion response as SSE events."""
    cmpl_id = f"cmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    for token in chat.generate_stream(prompt, max_tokens=max_tokens, temperature=temperature):
        yield f"data: {json.dumps({
            'id': cmpl_id, 'object': 'text_completion',
            'created': created, 'model': model,
            'choices': [{'index': 0, 'text': token, 'finish_reason': None}],
        })}\n\n"
        time.sleep(0.02)

    yield f"data: {json.dumps({
        'id': cmpl_id, 'object': 'text_completion',
        'created': created, 'model': model,
        'choices': [{'index': 0, 'text': '', 'finish_reason': 'stop'}],
    })}\n\n"
    yield "data: [DONE]\n\n"


def main():
    """CLI entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Guru — OpenAI-compatible server")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--db", default=os.environ.get("BRAIN_DB_PATH", str(Path.home() / "nexus-brain")))
    parser.add_argument("--model", default=os.environ.get("MODEL_NAME", "guru-v1"))
    args = parser.parse_args()

    print(f"Starting Guru server")
    print(f"  Host: {args.host}:{args.port}")
    print(f"  DB:   {args.db}")
    print(f"  Model: {args.model}")

    app = create_app(db_path=args.db, model_name=args.model)
    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
