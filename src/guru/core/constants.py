"""
Shared constants for the reasoning engine.

All configurable thresholds, word sets, and user-facing strings
live here — single source of truth, no duplication across modules.
"""

import re


def tokenize(text: str) -> list[str]:
    """Simple tokenizer: lowercase, split on non-alphanumeric."""
    return re.findall(r'[a-z0-9]+', text.lower())

# --- User-facing strings ---
# These are defaults. A future config layer can override them.
ABSTAIN_MESSAGE = "I don't know."
ABSTAIN_OOV_MESSAGE = "I don't know — none of those words are in my vocabulary."

# --- Word classification ---
# Function/stop words: high frequency, carry grammar not content.
# Used for: filtering query words, detecting generic neurons,
# preventing convergence jumps to non-content words.
FUNCTION_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "must", "of", "in", "to",
    "for", "with", "on", "at", "by", "from", "as", "into", "through",
    "during", "before", "after", "above", "below", "between", "out",
    "off", "over", "under", "and", "but", "or", "nor", "not", "so",
    "yet", "both", "either", "neither", "each", "every", "all", "any",
    "few", "more", "most", "other", "some", "such", "no", "only", "own",
    "same", "than", "too", "very", "just", "about", "up", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "if", "then",
    "because", "while", "although", "though", "even", "also", "it", "its",
    "how", "when", "where", "why", "there", "here",
})

# Structural words: appear in templates as fixed text (not slots).
# Superset of function words — includes common verbs that form
# sentence structure rather than carrying unique content.
STRUCTURAL_WORDS = FUNCTION_WORDS | frozenset({
    "wrote", "discovered", "invented", "created", "founded", "born", "died",
    "made", "built", "designed", "played", "won", "lost", "said", "told",
    "asked", "answered", "called", "named", "known", "used", "found",
    "gave", "took", "went", "came", "saw", "got", "put", "let", "set",
    "run", "cut", "hit", "cost", "read", "sing", "sang", "sung",
    "much", "many",
})

# Filter words: ignored when checking question-answer relevance.
# Superset of function words — includes interrogatives and polite fillers.
FILTER_WORDS = FUNCTION_WORDS | frozenset({
    "me", "tell", "please", "know", "explain", "describe", "current", "today",
})

# --- Learning ---
# How much co-occurring words pull toward each other in the matrix.
COOCCURRENCE_PULL = 0.3

# --- Generation thresholds ---
# Successor walk: confidence above this = grammar token (fast path)
GRAMMAR_CONFIDENCE_THRESHOLD = 0.8

# Convergence jump: max number of sentence-boundary crossings
MAX_CONVERGENCE_JUMPS = 2

# Query anchor: minimum weight of query vector in context blend
# (prevents generation from forgetting what was asked)
QUERY_ANCHOR_FLOOR = 0.4

# Paragraph: sentences scoring below this fraction of the best
# sentence's score are excluded (prevents noise sentences)
PARAGRAPH_RELEVANCE_FLOOR = 0.5

# --- Search parameters ---
# Default number of results for sparse/vector search
SEARCH_K = 20
SPARSE_SEARCH_K = 10

# --- Generation ---
# Default maximum tokens to generate
DEFAULT_MAX_TOKENS = 20

# Loop detection: tokens back to check for repetition
LOOP_DETECTION_WINDOW = 6

# Context blend weight in generation
CONTEXT_BLEND_WEIGHT = 0.3

# --- Brain persistence ---
# Maximum number of items in the persist queue before forced flush
MAX_PERSIST_QUEUE = 5000

# --- Graph traversal ---
# Maximum depth for graph walks
GRAPH_WALK_MAX_DEPTH = 10

# Generic word detection: frequency ratio threshold
GENERIC_WORD_THRESHOLD = 0.08

# Baseline sample size for statistical comparisons
BASELINE_SAMPLE_SIZE = 10

# --- Temporal decay ---
# Hours after which neuron confidence starts decaying
TEMPORAL_DECAY_HOURS = 24.0

# Seconds in an hour (used for temporal calculations)
SECONDS_PER_HOUR = 3600

# --- Tool timeouts ---
# Subprocess timeout for external commands (seconds)
SUBPROCESS_TIMEOUT = 10

# Code execution timeout (seconds)
CODE_EXEC_TIMEOUT = 5

# --- File paths (overridable via environment variables) ---
# Default data directory for encoder (GloVe cache, etc.)
# Override with ENCODE_DATA_DIR environment variable
DEFAULT_ENCODE_DATA_DIR = "/tmp/newgen-data"

# Default screenshot output path for browser tool
# Override with SCREENSHOT_OUTPUT_PATH environment variable
DEFAULT_SCREENSHOT_PATH = "/tmp/brain_screenshot.png"

# Default benchmark database path
# Override with BENCHMARK_DB_PATH environment variable
DEFAULT_BENCHMARK_DB_PATH = "/tmp/benchmark_brain"
