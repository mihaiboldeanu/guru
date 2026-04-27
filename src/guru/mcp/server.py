"""Guru MCP server — expose the brain as MCP tools."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from mcp.server.fastmcp import FastMCP

from guru.services.brain_service import BrainService


def _format_ask(result: dict) -> str:
    """Format an ask() result for display."""
    answer = result.get("answer", "No answer")
    strategy = result.get("strategy", "unknown")
    confidence = result.get("confidence", 0)
    hops = result.get("convergence_rounds", 0)
    trace = result.get("trace", "")
    lines = [
        f"Answer: {answer}",
        f"Strategy: {strategy}",
        f"Confidence: {confidence:.2f}",
        f"Hops: {hops}",
    ]
    if trace:
        lines.append(f"Trace: {trace}")
    return "\n".join(lines)


def _format_inspect(result: dict) -> str:
    """Format an inspect() result for display."""
    word = result.get("word", "unknown")
    known = result.get("known", False)
    if not known:
        return f"Word: {word}\nKnown: No"

    dim = result.get("dimension", "?")
    conf = result.get("confidence")
    succ = result.get("successors", 0)
    connections = result.get("connections", [])

    lines = [
        f"Word: {word}",
        f"Known: Yes",
        f"Dimension: {dim}",
        f"Confidence: {conf:.3f}" if conf is not None else "Confidence: N/A",
        f"Successors: {succ}",
        "Top connections:",
    ]
    for conn_word, weight in (connections or [])[:10]:
        lines.append(f"  - {conn_word} ({weight:.3f})")
    return "\n".join(lines)


def create_mcp_server(db_path: Optional[str] = None) -> FastMCP:
    """Create the MCP server with all tools registered."""
    mcp = FastMCP(
        name="guru",
        instructions=(
            "Guru is a graph-based reasoning engine. "
            "Use it to search knowledge, learn new facts, and correct answers. "
            "Knowledge persists across sessions."
        ),
    )

    # Lazy-init brain so user can set env vars before first call
    brain_ref: list[BrainService] = []

    def get_brain() -> BrainService:
        if not brain_ref:
            bp = db_path or os.environ.get(
                "BRAIN_DB_PATH", str(Path.home() / "nexus-brain")
            )
            brain_ref.append(BrainService(db_path=bp))
        return brain_ref[0]

    # --- Tools ---

    @mcp.tool()
    def ask(query: str) -> str:
        """Search the knowledge graph for an answer to a question.

        Use this as the primary tool for any factual question.
        The brain traverses a co-occurrence graph to find related concepts.

        Returns the answer, strategy (how it was found), confidence score,
        and number of reasoning hops.

        If confidence is low or strategy is "abstain", the brain doesn't
        know the answer reliably. Consider using teach() or correct() to
        add the knowledge.

        Examples:
            ask("What is the capital of France?")
            ask("Who discovered penicillin?")
            ask("Explain quantum entanglement")
        """
        if not query or len(query.strip()) < 2:
            return "Error: query must be at least 2 characters"
        try:
            brain = get_brain()
            result = brain.ask(query.strip())
            return _format_ask(result)
        except Exception as e:
            return f"Error querying brain: {e}"

    @mcp.tool()
    def teach(sentence: str, confidence: float = 0.5) -> str:
        """Teach the brain a new fact. The knowledge is persisted to disk.

        Use this to add new knowledge to the brain. The sentence is parsed,
        words are indexed, and co-occurrence edges are created. The brain
        will be able to answer questions about this fact after teaching.

        Args:
            sentence: A factual statement in natural language.
            confidence: Initial confidence score (0.0-1.0, default 0.5).
                        Use higher values for well-established facts.

        Examples:
            teach("Paris is the capital of France")
            teach("Water boils at 100 degrees Celsius at sea level")
            teach("Python was created by Guido van Rossum in 1991", confidence=0.9)
        """
        if not sentence or len(sentence.strip()) < 2:
            return "Error: sentence must be at least 2 characters"
        confidence = max(0.0, min(1.0, confidence))
        try:
            brain = get_brain()
            brain.teach(sentence.strip(), confidence=confidence)
            brain.flush()
            return f"Learned: {sentence.strip()}"
        except Exception as e:
            return f"Error teaching brain: {e}"

    @mcp.tool()
    def correct(question: str, answer: str) -> str:
        """Create a direct question→answer mapping for instant recall.

        Use this when the brain gives a wrong answer or when you want to
        guarantee a specific answer for a specific question. Creates a
        Tier 1 lookup that returns in <1ms on future queries.

        The question is normalized (content words extracted, sorted) so
        slight variations in phrasing still match.

        Prefer correct() over teach() when you have a clear Q→A pair
        and want guaranteed recall.

        Examples:
            correct("Who discovered penicillin?", "Alexander Fleming in 1928")
            correct("What is the speed of light?", "299,792,458 meters per second")
        """
        if not question or len(question.strip()) < 2:
            return "Error: question must be at least 2 characters"
        if not answer or len(answer.strip()) < 1:
            return "Error: answer must not be empty"
        try:
            brain = get_brain()
            brain.correct(question.strip(), answer.strip())
            brain.flush()
            return f"Corrected: '{question.strip()}' → '{answer.strip()}'"
        except Exception as e:
            return f"Error correcting brain: {e}"

    @mcp.tool()
    def protect(question: str, answer: str) -> str:
        """Create an immutable question→answer pair that cannot be overwritten.

        Use this for critical knowledge that must never change — identity
        information, safety guidelines, or foundational facts. Protected
        pairs take priority over all other knowledge and cannot be modified
        by teach() or correct().

        Note: Only available on BrainCSR backend. Returns an error on other
        backends (BrainLMDB, BrainCore).

        Args:
            question: The question to protect (normalized for matching).
            answer: The answer to lock in permanently.

        Examples:
            protect("Who are you?", "I am an AI assistant.")
            protect("What is 2+2?", "4")
        """
        if not question or len(question.strip()) < 2:
            return "Error: question must be at least 2 characters"
        if not answer or len(answer.strip()) < 1:
            return "Error: answer must not be empty"
        try:
            brain = get_brain()
            if not hasattr(brain, "protect"):
                return (
                    "Error: protect() is only available on BrainCSR backend. "
                    "Use correct() instead for this brain."
                )
            brain.protect(question.strip(), answer.strip())
            brain.flush()
            return f"Protected: '{question.strip()}' → '{answer.strip()}'"
        except Exception as e:
            return f"Error protecting: {e}"

    @mcp.tool()
    def search(topic: str, max_results: int = 5) -> str:
        """Search for concepts related to a topic in the knowledge graph.

        Use this to explore what the brain knows about a broad topic,
        find related concepts, or discover connections between ideas.

        Unlike ask() which returns a direct answer, search() returns
        related concepts and the convergence trace showing how the brain
        reasoned through the topic.

        Args:
            topic: The topic or concept to explore.
            max_results: Maximum number of related concepts to return (default 5).

        Examples:
            search("artificial intelligence")
            search("machine learning", max_results=10)
            search("climate change")
        """
        if not topic or len(topic.strip()) < 1:
            return "Error: topic must not be empty"
        max_results = max(1, min(max_results, 50))
        try:
            brain = get_brain()
            result = brain.ask(topic.strip())
            answer = result.get("answer", "")
            strategy = result.get("strategy", "unknown")
            confidence = result.get("confidence", 0)
            trace = result.get("convergence_trace", "")
            hop_trace = result.get("trace", "")

            lines = [f"Topic: {topic.strip()}", f"Strategy: {strategy}",
                     f"Confidence: {confidence:.2f}"]

            # Extract concepts from answer
            if answer:
                concepts = answer.split()[:max_results]
                lines.append(f"Related concepts ({len(concepts)}):")
                for i, concept in enumerate(concepts, 1):
                    lines.append(f"  {i}. {concept}")

            # Include convergence trace if available
            if trace:
                lines.append("Reasoning trace:")
                # Summarize trace (first 500 chars)
                trace_summary = trace[:500] + ("..." if len(trace) > 500 else "")
                lines.append(f"  {trace_summary}")

            if hop_trace:
                lines.append(f"Trace: {hop_trace}")

            return "\n".join(lines)
        except Exception as e:
            return f"Error searching brain: {e}"

    @mcp.tool()
    def inspect(topic: str) -> str:
        """Inspect what the brain knows about a specific word or concept.

        Use this to debug why the brain answered a certain way, to see
        what knowledge exists about a topic, or to understand the brain's
        internal representation of a concept.

        Returns detailed information including whether the word is known,
        its dimension in the vector space, confidence, successor count,
        and top co-occurrence connections.

        Examples:
            inspect("Python")
            inspect("quantum")
            inspect("photosynthesis")
        """
        if not topic or len(topic.strip()) < 1:
            return "Error: topic must not be empty"
        try:
            brain = get_brain()
            result = brain.inspect(topic.strip())
            if isinstance(result, dict):
                return _format_inspect(result)
            return str(result)
        except Exception as e:
            return f"Error inspecting brain: {e}"

    @mcp.tool()
    def health() -> str:
        """Check the brain's health and statistics.

        Use this to see how much knowledge the brain has stored,
        memory usage, disk space, and overall health status.

        Returns:
            neuron_count: Number of neurons in the brain
            word_count: Number of indexed words
            rss_mb: Memory usage in MB
            disk_free_gb: Available disk space
            death_risk: 0 = healthy, non-zero = degraded

        Examples:
            health()
        """
        try:
            brain = get_brain()
            h = brain.health()
            risk = h.get("death_risk", 0)
            status = "healthy" if risk == 0 else ("degraded" if risk < 50 else "critical")
            lines = [
                "Brain Health:",
                f"  Status: {status} (risk: {risk})",
                f"  Neurons: {h.get('neuron_count', 0):,}",
                f"  Words: {h.get('word_count', 0):,}",
                f"  RSS: {h.get('rss_mb', 0):.0f} MB",
                f"  Disk free: {h.get('disk_free_gb', 0):.0f} GB",
            ]
            if "persist_queue" in h:
                lines.append(f"  Persist queue: {h['persist_queue']}")
            if "system_avail_mb" in h and h["system_avail_mb"] is not None:
                lines.append(f"  System avail: {h['system_avail_mb']:.0f} MB")
            if "backend" in h:
                lines.append(f"  Backend: {h['backend']}")
            return "\n".join(lines)
        except Exception as e:
            return f"Error checking health: {e}"

    @mcp.tool()
    def forget(query: str) -> str:
        """Remove specific knowledge matching a query from the brain.

        Use this to surgically remove wrong or unwanted knowledge.
        Finds sentences whose concepts overlap with the query words
        and removes them, along with any matching Q→A pairs.

        Unlike prune(), forget() is targeted — it only removes knowledge
        related to the specific query.

        Examples:
            forget("Paramahansa Yogananda")  # Remove yoga guru contamination
            forget("wrong answer about topic")  # Remove specific wrong fact
        """
        if not query or len(query.strip()) < 2:
            return "Error: query must be at least 2 characters"
        try:
            brain = get_brain()
            result = brain.forget(query.strip())
            lines = ["Forget results:"]
            for key, value in result.items():
                lines.append(f"  {key}: {value}")
            return "\n".join(lines)
        except Exception as e:
            return f"Error forgetting: {e}"

    @mcp.tool()
    def prune(substring: str) -> str:
        """Bulk remove all knowledge containing a word or phrase.

        Use this to clean up contamination from common words that appear
        in unwanted contexts. Scans ALL sentences and deletes any whose
        text contains the given substring (case-insensitive).

        More aggressive than forget() — removes EVERYTHING containing the
        substring, not just related concepts.

        Examples:
            prune("Paramahansa Yogananda")  # Remove all yoga guru references
            prune("death row")  # Remove prison contamination
        """
        if not substring or len(substring.strip()) < 1:
            return "Error: substring must not be empty"
        try:
            brain = get_brain()
            result = brain.prune(substring.strip())
            lines = ["Prune results:"]
            for key, value in result.items():
                lines.append(f"  {key}: {value}")
            return "\n".join(lines)
        except Exception as e:
            return f"Error pruning: {e}"

    @mcp.tool()
    def heal() -> str:
        """Compact the brain, remove orphaned data, recompute death risk.

        Use this to clean up the brain after heavy teaching/pruning.
        Compacts LMDB, vacuums SQLite, and recomputes health metrics.

        Returns before/after stats including death risk change.

        Examples:
            heal()
        """
        try:
            brain = get_brain()
            result = brain.heal()
            lines = ["Heal results:"]
            for key, value in result.items():
                lines.append(f"  {key}: {value}")
            return "\n".join(lines)
        except Exception as e:
            return f"Error healing: {e}"

    return mcp


def main():
    """CLI entry point for the MCP server."""
    import argparse

    parser = argparse.ArgumentParser(description="Guru MCP Server")
    parser.add_argument(
        "--db",
        default=os.environ.get("BRAIN_DB_PATH", str(Path.home() / "nexus-brain")),
        help="Path to brain database directory",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse"],
        default="stdio",
        help="Transport protocol (default: stdio)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Port for SSE transport (default: 8001)",
    )
    args = parser.parse_args()

    mcp = create_mcp_server(db_path=args.db)

    print(f"Guru MCP Server — db: {args.db}, transport: {args.transport}")
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
