"""Chat service — handles chat completions and responses."""

import re
from typing import Iterator

from guru.core.constants import FILTER_WORDS
from guru.core.tools import ToolRouter
from guru.services.brain_service import BrainService


class ChatService:
    """Service layer for chat operations.

    Handles the full chat flow: brain query → tools fallback → response.
    """

    def __init__(
        self, brain: BrainService, web_search: bool = True, code_eval: bool = True
    ):
        self.brain = brain
        self.tools = ToolRouter(web_search=web_search, code_eval=code_eval)

    def respond(
        self,
        message: str,
        context: str = "",
        max_tokens: int = 30,
        temperature: float = 0.7,
    ) -> dict:
        """Full chat response pipeline.

        Returns dict with: answer, source, strategy, hops, confidence
        """
        raw_brain = self.brain.get_raw_brain()

        # Intercept: math/code queries handled by eval before brain
        eval_result = self.tools.on_query(message, raw_brain)
        if eval_result:
            return {
                "answer": eval_result,
                "source": "compute",
                "strategy": "math",
                "hops": 0,
                "confidence": 1.0,
            }

        try:
            ask_result = self.brain.ask(message, auto_learn=False)
        except Exception as e:
            return {
                "answer": f"Error: {type(e).__name__}: {e}",
                "source": "error",
                "strategy": "error",
                "hops": 0,
                "confidence": 0.0,
            }

        strategy = ask_result.get("strategy", "abstain")
        hops = ask_result.get("convergence_rounds", 0)
        confidence = ask_result.get("confidence", 0.0)
        answer = ask_result.get("answer", "")

        # Filter garbage from convergence
        is_garbage = (
            not answer
            or "may refer to" in answer
            or (
                strategy != "qa_direct"
                and answer.strip().endswith("?")
                and len(answer) > 50
            )
        )

        # Check relevance for non-direct answers
        if not is_garbage and strategy != "qa_direct":
            q_words = set(re.findall(r"[a-z]+", message.lower())) - FILTER_WORDS
            a_words = set(re.findall(r"[a-z]+", answer.lower()))
            overlap = q_words & a_words
            if len(q_words) >= 2 and len(overlap) < 2:
                is_garbage = True

        if strategy != "abstain" and not is_garbage:
            return {
                "answer": answer,
                "source": "brain",
                "strategy": strategy,
                "hops": hops,
                "confidence": confidence,
            }

        # Brain doesn't know — try web search
        web_result = self.tools.on_miss(message, raw_brain)
        if web_result:
            self.brain.correct(message, web_result)
            return {
                "answer": web_result,
                "source": "web",
                "strategy": "web_search",
                "hops": 0,
                "confidence": 0.7,
            }

        # Nothing found
        return {
            "answer": (
                "I don't know the answer to that yet. "
                "Can you teach me? Just tell me the answer and I'll remember it."
            ),
            "source": "none",
            "strategy": "abstain",
            "hops": hops,
            "confidence": 0.0,
        }

    def generate_stream(
        self,
        message: str,
        max_tokens: int = 30,
        temperature: float = 0.7,
    ) -> Iterator[str]:
        """Generate response and yield token-by-token for streaming."""
        gen_result = self.brain.generate(
            message, max_tokens=max_tokens, temperature=temperature
        )
        text = gen_result.get("text", "").strip()
        tokens = text.split() if text else ["I don't know."]

        for token in tokens:
            yield token

    @staticmethod
    def extract_user_message(messages: list[dict]) -> str:
        """Extract the last user message from conversation."""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return msg["content"]
        return messages[-1]["content"] if messages else ""

    @staticmethod
    def extract_context(messages: list[dict]) -> str:
        """Build context from full conversation."""
        return " ".join(msg["content"] for msg in messages[-10:])

    @staticmethod
    def count_tokens(text: str) -> int:
        """Rough token count."""
        return len(text.split())
