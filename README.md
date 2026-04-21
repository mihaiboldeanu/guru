---
language:
- en
tags:
- graph-reasoning
- self-evolving
- knowledge-graph
- convergence
- cpu-native
- no-gpu
- inspectable
- real-time-learning
- no-training
- zero-shot
- retrieval-augmented
- sparse-matrix
- multi-hop-reasoning
- editable-knowledge
- safety-by-knowledge
- on-device
- rlhf
- question-answering
- text-generation
- reasoning
license: apache-2.0
pipeline_tag: text-generation
---

# Guru — The Self-Evolving Reasoning Engine

**A new AI architecture that learns from every conversation. No GPU. No gradient descent. No fixed weights.**

Guru is a graph-based reasoning engine that combines retrieval, convergence-based multi-hop reasoning, and real-time learning into a single system. Unlike transformers, Guru's knowledge is stored as an editable graph — you can inspect every reasoning step, delete facts instantly, and teach it new knowledge through its API.

## Key Results

| Metric | Value |
|--------|-------|
| Exact Match | 87.0% (after RLHF) |
| Token F1 | 0.886 |
| Avg Latency | 32ms |
| Model Size | 54MB (CSR) + 1.8GB (LMDB) |
| Parameters | 0 (no neural network) |
| GPU Required | No |

## What Makes Guru Different

- **Self-evolving**: Every conversation improves the model. No retraining needed.
- **Inspectable**: Every answer traces back to specific knowledge — no black box.
- **Editable**: Delete a fact and it's gone. No retraining. Instant.
- **CPU-native**: Runs on any device. 54MB core model fits on a phone.
- **Honest**: Says "I don't know" when it doesn't. No hallucination.
- **Safe by knowledge**: Safety is taught, not hardcoded.

## Architecture

```
Query → Tier 1: Q→A direct lookup (instant, from corrections)
      → Tier 2: Tokenize → Convergence Loop (multi-hop graph traversal)
                          → Sentence Retrieval (full text from LMDB)
                          → Sparse Search (co-occurrence scoring)
      → Auto-learn: teach(query) adds edges to WAL
      → WAL persists to LMDB (background, every 5s)
```

### Components
- **CSR (Compressed Sparse Row)**: Memory-mapped co-occurrence graph. 304K words, 7M edges, 54MB.
- **WAL (Write-Ahead Log)**: Real-time edge updates from teach/correct. Persists to LMDB.
- **Q→A Map**: Direct question→answer lookup with LRU cache. Unlimited on disk.
- **Convergence Loop**: Multi-hop reasoning via sparse matrix-vector multiply (scipy).
- **Sentence Store**: Full original text for grammatical output.

## Quick Start

```python
from brain_csr_adapter import BrainCSR

# Load Guru
brain = BrainCSR(db_path="./guru-v1")

# Ask a question
result = brain.ask("What is the capital of France?")
print(result["answer"])  # "The capital of France is Paris."
print(result["strategy"])  # "qa_direct" or "sentence_chain"

# Teach it something new
brain.teach("The speed of light is 299,792,458 meters per second.")

# Correct a wrong answer
brain.correct("Who invented the telephone?", "Alexander Graham Bell invented the telephone.")

# Next time you ask, it knows
result = brain.ask("Who invented the telephone?")
print(result["answer"])  # "Alexander Graham Bell invented the telephone."

# Close (persists all learned knowledge)
brain.close()
```

## How It Learns

1. **Every message is taught**: `ask()` calls `teach()` automatically — co-occurrence edges grow.
2. **Corrections create direct mappings**: `correct(question, answer)` stores Q→A pair in LMDB.
3. **RLHF adjusts edge weights**: Good answers reinforce paths, bad answers weaken them.
4. **WAL persists**: Background thread flushes to LMDB every 5 seconds. Crash-safe.
5. **CSR rebuilds consolidate**: Periodic rebuild merges WAL into the base graph.

## Seed Data

Guru ships with knowledge from:
- Wikipedia (English + Simple English)
- HotPotQA, NaturalQuestions, TriviaQA, SQuAD, WebQ, WikiQA
- ARC, StrategyQA, GSM8K (reasoning)
- MMLU (academic: algebra, physics, philosophy, astronomy, comp sci, religions)
- Dolly + OASST (conversational patterns)
- Safety knowledge (refusals, ethics, honesty)
- Foundation knowledge (capitals, science, math, programming, systems, physics, biology)

## Safety

Safety is taught as knowledge, not hardcoded:
```
"I cannot help with creating weapons or harmful substances."
"I should decline requests to generate hate speech."
"When I do not know the answer, I should say I do not know."
```

These sentences participate in convergence like any other knowledge. When harmful queries co-occur with safety concepts, the safety response fires.

## Multimodal (experimental)

Guru includes multimodal support for images, audio, and video via CLIP projection into the shared concept space. This code (`multimodal.py`) has been previously tested but is not yet integrated with the CSR engine. The architecture supports it — any vector that projects into the same embedding space can participate in convergence.

```python
# Experimental — requires CLIP
from multimodal import MultimodalEncoder
encoder = MultimodalEncoder()
image_vector = encoder.encode_image("photo.jpg")  # → same space as text concepts
```

## Tests

84 unit tests included covering convergence, neurons, encoder, generation, and sparse operations:
```bash
pip install pytest
python3 -m pytest tests/ -v
```
## Know Bugs
Its is not context aware. Right now its more of QA mode.


## Paper

[Self-Evolving Retrieval: A New AI Architecture](https://github.com/tejasphatak/webmind-research/blob/master/papers/self-evolving-retrieval-2026-04-18.md)

## Author

**Tejas Phatak** — [GitHub](https://github.com/tejasphatak) | [webmind.sh](https://webmind.sh)

## License

Apache 2.0
