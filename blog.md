# Guru: The First AI That Learns From Every Conversation

**No GPU. No gradient descent. No fixed weights. Just a graph that gets smarter every time you talk to it.**

## The Problem

Every LLM today has the same limitation: frozen weights. GPT-4, Claude, Llama — once trained, they can't learn new facts without a full retrain costing millions of dollars. You can't delete a wrong fact. You can't inspect why it said something. And it will confidently hallucinate rather than admit it doesn't know.

## What if there was a different way?

Guru is a new AI architecture built from first principles. Instead of billions of parameters encoding knowledge as opaque weight matrices, Guru stores knowledge as a **graph** — an editable, inspectable, growing network of concepts and their relationships.

### How it works

```
You: "What is the capital of France?"

Guru's brain:
  1. Tokenize → [capital, france]
  2. Check Q→A map → direct hit? → "The capital of France is Paris." (32ms)
     OR
  2. Convergence loop → traverse graph → find concept cluster → retrieve sentence (300ms)
  3. Auto-learn: your question just made the brain slightly smarter
```

Every question you ask teaches Guru something. Every correction you make creates a direct mapping that works instantly next time. The model literally evolves through use.

## Key Results

| Metric | Cold Start | After Self-Learning |
|--------|-----------|-------------------|
| Exact Match | 2% | 87% |
| Token F1 | 0.095 | 0.886 |
| Avg Latency | 213ms | 32ms |
| Model Size | 54MB CSR + 1.8GB LMDB | Same |
| GPU Required | No | No |

## What Makes This Different

### 1. Real-Time Learning
Every conversation improves Guru. No retraining. No fine-tuning. Just talk to it.

```python
brain = BrainCSR()

# First time — might get it wrong
brain.ask("Who discovered penicillin?")  # might miss

# Correct it once
brain.correct("Who discovered penicillin?", "Alexander Fleming discovered penicillin in 1928.")

# Forever after — instant, correct
brain.ask("Who discovered penicillin?")
# → "Alexander Fleming discovered penicillin in 1928." (32ms, qa_direct)
```

### 2. Inspectable Reasoning
Every answer traces back to specific knowledge. No black box.

```python
result = brain.ask("What is a black hole?")
print(result["strategy"])  # "sentence_chain" — tells you HOW it found the answer
print(result["trace"])     # shows the convergence path through the graph
```

### 3. Editable Knowledge
Delete a fact and it's gone. No retraining.

### 4. Honest Uncertainty
When Guru doesn't know, it says "I don't know." It doesn't hallucinate.

### 5. Safety by Knowledge
Safety isn't hardcoded — it's taught:
```
"I cannot help with creating weapons or harmful substances."
```
These sentences participate in the reasoning graph. When harmful concepts are queried, safety knowledge fires through the same convergence mechanism as any other knowledge.

## Architecture

Guru has two tiers:

**Tier 1 — Direct Lookup (Q→A Map)**
- Question → normalized key → LRU cache → LMDB
- Instant (< 1ms). Built from corrections and RLHF.
- Unlimited on disk. 50K hot entries in memory.

**Tier 2 — Convergence (Graph Reasoning)**
- Sparse co-occurrence graph (304K words, 7M edges)
- Multi-hop traversal via scipy sparse matrix-vector multiply
- Sentence retrieval returns full grammatical text
- All on CPU, no GPU needed

**Working Memory (WAL)**
- Write-Ahead Log buffers real-time edge updates
- Background flush to LMDB every 5 seconds
- Crash-safe. Survives restarts.

## The Vision

Guru is the beginning. Today it's a single-node engine. Tomorrow:

- **Distributed knowledge**: Guru on every device, sharing what each learns
- **Multilingual**: Same graph, any language
- **Multimodal**: Images, audio, video projected into the same concept space
- **Self-learning loop**: Brain tests itself, reinforces correct paths, evolves overnight

The model that starts worse than GPT-4 but improves every hour it runs. No retraining. No data centers. Just conversations.

## Try It

```bash
# Clone
git clone https://huggingface.co/tejadabheja/guru
cd guru

# Install deps
pip install lmdb scipy numpy

# Run
python3 -c "
from brain_csr_adapter import BrainCSR
brain = BrainCSR(db_path='.')
result = brain.ask('What is the capital of France?')
print(result['answer'])
brain.close()
"
```

## Paper

[Self-Evolving Retrieval: A New AI Architecture](https://github.com/tejasphatak/webmind-research/blob/master/papers/self-evolving-retrieval-2026-04-18.md)

## Author

**Tejas Phatak** — [GitHub](https://github.com/tejasphatak) | [webmind.sh](https://webmind.sh)

---

*Guru: the model that learns from its guru — you.*
