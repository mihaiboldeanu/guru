# Guru

Graph-based reasoning engine. Knowledge stored as an editable co-occurrence graph — not neural network weights. No GPU, no gradient descent, runs on CPU.

Forked from [tejadabheja/guru](https://huggingface.co/tejadabheja/guru/tree/main).

**Current state:** experimental. Works well for domain-specific knowledge you teach it directly. General knowledge coverage is sparse — ~50% of queries either echo back or fail. Useful as a persistent knowledge base for specific projects, not a general-purpose QA system.

## Quick start

```bash
# Install
git clone https://github.com/mihaiboldeanu/guru.git
cd guru
uv sync

# Python API
python -c "
from guru.services.brain_service import BrainService
brain = BrainService(db_path='./brain.lmdb')
brain.teach('Paris is the capital of France')
brain.flush()
print(brain.ask('capital of France'))
brain.close()
"

# REST API
uv run guru-serve --port 8000

# MCP server (for Claude, Cursor, etc.)
uv run guru-mcp --db ./brain.lmdb
```

## Installation

```bash
# Basic
uv sync

# With MCP tools
uv sync --extra mcp

# Full (multimodal, web search, dev)
uv sync --all-extras
```

## Usage

### Python API

```python
from guru.services.brain_service import BrainService

brain = BrainService(db_path="./my_brain")

# Teach facts
brain.teach("Paris is the capital of France")
brain.teach("London is the capital of England")

# Ask questions
result = brain.ask("capital of France")
print(result["answer"])       # "paris capital france"
print(result["confidence"])   # 0.85
print(result["strategy"])     # "qa_direct" | "sentence_chain" | "abstain"

# Correct answers (creates direct Q→A mapping)
brain.correct("Who discovered penicillin?", "Alexander Fleming in 1928")

# Persist
brain.flush()
brain.close()
```

### REST API

```bash
# Start server
uv run guru-serve --port 8000

# Chat completions (OpenAI-compatible)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "capital of france"}]}'

# Teach
curl -X POST http://localhost:8000/v1/teach \
  -H "Content-Type: application/json" \
  -d '{"sentence": "Tokyo is the capital of Japan"}'

# Health check
curl http://localhost:8000/health
```

Open browser at `http://localhost:8000` for web chat UI.

### Docker

```bash
docker build -t guru .
docker run -p 8000:8000 -v brain-data:/data/brain guru
```

## MCP Server

Run as an [MCP](https://modelcontextprotocol.io) server for Claude Desktop, Cursor, Zed, etc.

```bash
# Install as tool
uv tool install guru --with mcp

# Start MCP server
guru-mcp --db /path/to/brain
```

Claude Desktop config:
```json
{
  "mcpServers": {
    "guru": {
      "command": "guru-mcp",
      "args": ["--db", "/path/to/brain"]
    }
  }
}
```

### MCP Tools

| Tool | Description |
|------|-------------|
| `ask(query)` | Search knowledge graph for an answer |
| `teach(sentence, confidence)` | Learn a new fact (persists) |
| `correct(question, answer)` | Create direct Q→A mapping |
| `protect(question, answer)` | Create immutable Q→A mapping |
| `search(topic, max_results)` | Find related concepts |
| `inspect(topic)` | Inspect what the brain knows |
| `health()` | Check brain metrics |
| `forget(word)` | Remove a neuron and its edges |
| `prune(threshold)` | Remove low-confidence sentences |
| `heal()` | Rebuild isolated neurons |

## CLI Commands

| Command | Description |
|---------|-------------|
| `uv run guru-serve` | Start the API server |
| `uv run guru-mcp` | Start the MCP server |
| `uv run guru-build-csr` | Build CSR files from LMDB |
| `uv run guru-build-seed` | Curate seed dataset |
| `uv run guru-feed` | Feed data into LMDB |
| `uv run guru-migrate` | Migrate SQLite → LMDB |
| `uv run guru-benchmark` | Run benchmarks |

## Architecture

### Query pipeline

```
Query → Tier 1: Q→A Direct Lookup (LRU + LMDB, <1ms)
      → Tier 2: Convergence Loop (multi-hop graph traversal, ~250ms)
              → Co-occurrence Search (sparse matrix)
              → Sentence Retrieval (full text from LMDB)
      → Confidence Floor (abstain if confidence < 0.15)
      → Web Search fallback (optional, DuckDuckGo + Wikipedia)
```

### Knowledge storage

| Component | Format | Purpose |
|-----------|--------|---------|
| CSR graph | 3 memmap files | Co-occurrence edges |
| LMDB | B-tree database | Neurons, sentences, word mappings |
| Q→A Map | LRU (50K) + LMDB | Direct question→answer mappings |
| WAL | In-memory + LMDB | Persistent edge updates |

### Convergence loop

Replaces transformer attention with graph traversal:

1. Encode query → sparse profile from CSR rows
2. Hop: find neighbors via sparse matrix-vector multiply
3. Blend neighbors with query anchor (prevents drift)
4. Repeat until profile stabilizes or max hops reached
5. Extract top-K concepts → sentence retrieval → answer

Mathematically equivalent to Personalized PageRank on the co-occurrence graph.

## HTTP Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/chat/completions` | POST | OpenAI-compatible chat |
| `/v1/completions` | POST | Legacy completions |
| `/v1/teach` | POST | Teach new knowledge |
| `/v1/correct` | POST | Correct a Q→A pair |
| `/v1/protect` | POST | Protect a Q→A pair |
| `/v1/forget` | POST | Forget a word |
| `/v1/prune` | POST | Prune low-confidence sentences |
| `/v1/models` | GET | List available models |
| `/v1/tools/configure` | POST | Enable/disable tools |
| `/health` | GET | Health and metrics |
| `/` | GET | Web chat UI |

## Known Issues

- **Cold-start accuracy is low** — needs corrections or direct teaching
- **Question echoes** — if you teach "What is X?" without a definition, it echoes back
- **No compositional generalization** — cannot chain A→B→C reliably
- **Undirected edges** — "X capital of Y" == "Y capital of X"
- **Limited context** — ~10 convergence hops max
- **Sparse general knowledge** — not a replacement for an LLM or search engine

## Resource Usage

| Resource | Value |
|----------|-------|
| CSR on disk | ~54 MB |
| LMDB on disk | ~1.8 GB |
| RSS at inference | ~800 MB |
| GPU required | No |

## Project Structure

```
src/guru/
├── core/          # Brain, engine, convergence, CSR, encoder
├── services/      # High-level business logic
├── api/           # Flask API layer
├── mcp/           # MCP server
├── scripts/       # CLI tools
└── webmind/       # Backward compatibility
```

## License

Apache 2.0
