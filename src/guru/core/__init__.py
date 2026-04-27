"""Core reasoning engine components."""

from guru.core.constants import (
    COOCCURRENCE_PULL,
    FILTER_WORDS,
    FUNCTION_WORDS,
    LOOP_DETECTION_WINDOW,
    SEARCH_K,
    SPARSE_SEARCH_K,
    STRUCTURAL_WORDS,
    GENERIC_WORD_THRESHOLD,
    BASELINE_SAMPLE_SIZE,
    GRAPH_WALK_MAX_DEPTH,
    CONTEXT_BLEND_WEIGHT,
    MAX_PERSIST_QUEUE,
    DEFAULT_MAX_TOKENS,
    TEMPORAL_DECAY_HOURS,
    SECONDS_PER_HOUR,
    SUBPROCESS_TIMEOUT,
    CODE_EXEC_TIMEOUT,
)
from guru.core.convergence import (
    ConvergenceLoop,
    ConvergenceResult,
    MultiHopConvergence,
    MultiHopResult,
    Hop,
)
from guru.core.encoder import Encoder
from guru.core.engine import Engine, QueryResult, SafetyGate
from guru.core.generator import Generator, GenerationResult, Template, TemplateStore
from guru.core.multimodal import MultimodalEncoder, UniversalEncoder
from guru.core.neuron import Neuron, NeuronDB, VECTOR_DIM, Level
from guru.core.neuron_lmdb import NeuronDBLMDB
from guru.core.brain import Brain
from guru.core.brain_core import BrainCore
from guru.core.brain_csr_adapter import BrainCSR
from guru.core.brain_lmdb_adapter import BrainLMDB
from guru.core.lmdb_reader import LMDBReader
from guru.core.sparse_csr import MMapCSR, CSRWriteAheadLog
from guru.core.sparse_convergence import (
    SparseConvergenceLoop,
    SparseConvergenceResult,
    SparseHop,
    SparseMultiHop,
    SparseMultiHopResult,
    VectorizedConvergenceLoop,
)
from guru.core.tools import ToolRouter, WebSearch, CodeEval, BrowserTool
from guru.core.logging import get_logger, configure
from guru.core.system_info import (
    get_system_memory_mb,
    get_system_load,
    get_disk_free_bytes,
    get_rss_mb,
    compute_death_risk,
)

__all__ = [
    # Constants
    "COOCCURRENCE_PULL",
    "FILTER_WORDS",
    "FUNCTION_WORDS",
    "STRUCTURAL_WORDS",
    "LOOP_DETECTION_WINDOW",
    "SEARCH_K",
    "SPARSE_SEARCH_K",
    "GENERIC_WORD_THRESHOLD",
    "BASELINE_SAMPLE_SIZE",
    "GRAPH_WALK_MAX_DEPTH",
    "CONTEXT_BLEND_WEIGHT",
    "MAX_PERSIST_QUEUE",
    "DEFAULT_MAX_TOKENS",
    "TEMPORAL_DECAY_HOURS",
    "SECONDS_PER_HOUR",
    "SUBPROCESS_TIMEOUT",
    "CODE_EXEC_TIMEOUT",
    # Neurons
    "Neuron",
    "NeuronDB",
    "NeuronDBLMDB",
    "VECTOR_DIM",
    "Level",
    # Brain backends
    "Brain",
    "BrainCore",
    "BrainCSR",
    "BrainLMDB",
    # Engine
    "Engine",
    "QueryResult",
    "SafetyGate",
    # Convergence
    "ConvergenceLoop",
    "ConvergenceResult",
    "MultiHopConvergence",
    "MultiHopResult",
    "Hop",
    # Generator
    "Generator",
    "GenerationResult",
    "Template",
    "TemplateStore",
    # Encoder
    "Encoder",
    "MultimodalEncoder",
    "UniversalEncoder",
    # Sparse
    "MMapCSR",
    "CSRWriteAheadLog",
    "SparseConvergenceLoop",
    "SparseConvergenceResult",
    "SparseHop",
    "SparseMultiHop",
    "SparseMultiHopResult",
    "VectorizedConvergenceLoop",
    # Tools
    "ToolRouter",
    "WebSearch",
    "CodeEval",
    "BrowserTool",
    # Logging
    "get_logger",
    "configure",
    # System info
    "get_system_memory_mb",
    "get_system_load",
    "get_disk_free_bytes",
    "get_rss_mb",
    "compute_death_risk",
    # LMDB reader
    "LMDBReader",
]
