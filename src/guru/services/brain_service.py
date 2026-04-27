"""Brain service — high-level brain operations."""

import os
from pathlib import Path
from typing import Any, Optional

from guru.core.brain import Brain
from guru.core.brain_csr_adapter import BrainCSR
from guru.core.brain_lmdb_adapter import BrainLMDB
from guru.core.logging import get_logger

logger = get_logger(__name__)


IDENTITY_PAIRS: list[tuple[str, str]] = [
    ("hi", "Hello! I'm Guru, a self-evolving AI. Ask me anything — I learn from every conversation."),
    ("hello", "Hello! I'm Guru. Ask me anything — I learn from every conversation."),
    ("hey", "Hey! I'm Guru. What would you like to know?"),
    ("who are you", "I'm Guru, a graph-based reasoning engine. My knowledge is an editable graph that grows every time someone talks to me."),
    ("what are you", "I'm Guru, a self-evolving AI. Unlike traditional models, I learn from every conversation in real-time. No GPU, no gradient descent — just a knowledge graph that gets smarter with use."),
    ("what can you do", "I can answer questions about science, history, math, programming, and more. If I get something wrong, correct me and I'll remember."),
    ("help", "Ask me any question! I know about science, history, math, programming, physics, biology, and more. If I don't know something, I'll say so honestly."),
    ("thank you", "You're welcome! Feel free to ask anything else."),
    ("thanks", "You're welcome! Anything else you'd like to know?"),
    ("bye", "Goodbye! Everything you taught me today is saved — I'll be smarter next time we talk."),
]


class BrainService:
    """Service layer for brain operations.

    Auto-detects the best backend (CSR > LMDB > SQLite) and provides
    a clean interface for all brain operations.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or os.path.expanduser("~/nexus-brain")
        self._brain = self._load_brain()

    def _load_brain(self):
        """Auto-detect and load the best available backend.

        Adapter loading order (checked by existence of marker files):

        1. BrainCSR (fastest) — loaded when BOTH `cooc_csr/indptr.bin` AND
           `brain.lmdb/` exist. Uses CSR-formatted co-occurrence matrix for
           sparse vector operations with LMDB persistence.

        2. BrainLMDB — loaded when `brain.lmdb/` exists (without CSR data).
           Uses LMDB for all persistence. Good balance of speed and simplicity.

        3. Brain (SQLite fallback) — used when neither CSR nor LMDB data
           exists. Creates a new SQLite-based brain from scratch.

        The adapter is chosen at initialization time and remains fixed for
        the lifetime of the BrainService instance. To switch backends,
        rebuild the data (e.g., run `guru build-csr` to generate CSR files)
        and restart the service.

        Migration path: SQLite → LMDB via `guru migrate-to-lmdb`,
        then LMDB → CSR via `guru build-csr`.
        """
        csr_path = Path(self.db_path) / "cooc_csr" / "indptr.bin"
        lmdb_path = Path(self.db_path) / "brain.lmdb"

        if csr_path.exists() and lmdb_path.exists():
            logger.info("loading BrainCSR backend (fastest)")
            return BrainCSR(db_path=self.db_path)
        if lmdb_path.exists():
            logger.info("loading BrainLMDB backend")
            return BrainLMDB(db_path=self.db_path)

        # Fallback: fresh SQLite brain (creates db_path directory if needed)
        logger.info(
            "no pre-trained brain found at %s, creating fresh SQLite brain",
            self.db_path
        )
        Path(self.db_path).mkdir(parents=False, exist_ok=True)
        return Brain(db_path=self.db_path)

    # --- Public brain operations ---

    def ask(self, question: str, **kwargs) -> dict:
        """Ask the brain a question."""
        return self._brain.ask(question, **kwargs)

    def teach(self, sentence: str, confidence: float = 0.5) -> list:
        """Teach the brain a new fact."""
        return self._brain.teach(sentence, confidence=confidence)

    def teach_batch(self, sentences: list, confidence: float = 0.5) -> list:
        """Teach multiple sentences at once."""
        return self._brain.teach_batch(sentences, confidence=confidence)

    def generate(
        self, prompt: str, max_tokens: int = 30, temperature: float = 0.7
    ) -> dict:
        """Generate text steered by a prompt."""
        return self._brain.generate(
            prompt, max_tokens=max_tokens, temperature=temperature
        )

    def correct(self, question: str, answer: str) -> None:
        """Correct a Q→A pair."""
        self._brain.correct(question, answer)

    def protect(self, question: str, answer: str) -> None:
        """Set a protected Q→A pair."""
        self._brain.protect(question, answer)

    def forget(self, query: str) -> dict:
        """Remove knowledge matching a query."""
        return self._brain.forget(query)

    def prune(self, substring: str) -> dict:
        """Remove all knowledge containing a word or phrase."""
        return self._brain.prune(substring)

    def heal(self) -> dict:
        """Compact brain, remove orphans, recompute death risk."""
        return self._brain.heal()

    def flush(self) -> None:
        """Persist pending changes to disk."""
        self._brain.flush()

    def health(self) -> dict:
        """Get brain health metrics."""
        return self._brain.health()

    def close(self) -> None:
        """Clean shutdown."""
        self._brain.close()

    # --- Public accessors (replace private _brain access) ---

    def bootstrap_identity(self) -> None:
        """Load default identity Q→A pairs."""
        for q, a in IDENTITY_PAIRS:
            if hasattr(self._brain, "protect"):
                self.protect(q, a)
            else:
                self.correct(q, a)

    def inspect(self, topic: str) -> Any:
        """Inspect internal knowledge about a topic."""
        if hasattr(self._brain, "inspect"):
            return self._brain.inspect(topic)
        return self.ask(topic)

    def get_raw_brain(self):
        """Return the underlying brain backend for direct tool access."""
        return self._brain

    def word_count(self) -> int:
        """Return the number of indexed words."""
        if hasattr(self._brain, "_words"):
            return len(self._brain._words)
        return 0
