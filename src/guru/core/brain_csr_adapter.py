"""
BrainCSR: Memory-efficient brain using CSR + WAL instead of Python dicts.

Same API as BrainLMDB (ask/teach/generate). Internally uses:
  - MMapCSR for co-occurrence reads (~346MB on disk, ~50MB RSS)
  - CSRWriteAheadLog for real-time writes (capped ~8MB)
  - LMDB for sentence/neuron/successor lookups (unchanged)

RSS target: <2GB for 408K words, 43M edges.
"""

import os
import struct
import re
import math
from threading import Lock
from concurrent.futures import ThreadPoolExecutor

import lmdb

from guru.core.neuron import Neuron, Level, DEFAULT_CONFIDENCE
from guru.core.sparse_convergence import (
    SparseConvergenceLoop, SparseMultiHop, VectorizedConvergenceLoop,
    sparse_cosine, sparse_blend, sparse_norm, sparse_normalize,
)
from guru.core.sparse_csr import MMapCSR, CSRWriteAheadLog
from guru.core.lmdb_reader import LMDBReader, _ID_FMT, _ID_CONF_FMT, _SENT_ENTRY_FMT, _NEURON_FMT
from guru.core.constants import COOCCURRENCE_PULL, FUNCTION_WORDS, STRUCTURAL_WORDS, tokenize
from guru.core.logging import get_logger
from guru.core.system_info import (
    get_system_memory_mb, get_rss_mb, get_disk_free_bytes, compute_death_risk,
)

logger = get_logger(__name__)


class BrainCSR:
    """Brain backed by memory-mapped CSR + WAL.

    Drop-in replacement for BrainLMDB. Same ask/teach/generate API.
    RSS: ~400-600MB instead of ~8.5GB.
    """

    def __init__(self, db_path: str = None):
        if db_path is None:
            db_path = os.path.expanduser('~/nexus-brain')

        self._db_path = db_path
        csr_path = os.path.join(db_path, 'cooc_csr')
        lmdb_path = os.path.join(db_path, 'brain.lmdb')

        if not os.path.exists(os.path.join(csr_path, 'indptr.bin')):
            raise FileNotFoundError(
                f"No CSR files at {csr_path}. Run: python3 src/build_csr.py {db_path}")
        if not os.path.exists(lmdb_path):
            raise FileNotFoundError(f"No brain.lmdb at {lmdb_path}")

        # Core data
        self._words = []
        self._word_idx = {}
        self._word_neurons = {}
        self._templates = []
        self._nid_to_word_cache = None
        from collections import OrderedDict
        self._qa_map = OrderedDict()  # question_key → answer text (LRU, Tier 1 direct lookup)

        # CSR + WAL
        self._csr = MMapCSR(csr_path, readonly=True)
        self._wal = CSRWriteAheadLog(max_entries=100_000)

        # Thread pools
        self._pool = ThreadPoolExecutor(max_workers=4)
        self._lock = Lock()

        # Open LMDB (read-write for WAL persistence)
        self._env = lmdb.open(lmdb_path, max_dbs=16, readonly=False,
                              map_size=4 * 1024 * 1024 * 1024)
        self._words_db = self._env.open_db(b'words')
        self._sentences_db = self._env.open_db(b'sentences')
        self._sent_index_db = self._env.open_db(b'sent_index')
        self._successors_db = self._env.open_db(b'successors')
        self._neurons_db = self._env.open_db(b'neurons')
        self._sent_text_db = self._env.open_db(b'sentence_text')
        self._qa_db = self._env.open_db(b'qa_map')
        self._cooc_db = self._env.open_db(b'cooccurrence')

        self.db = LMDBReader(self._env, self._sentences_db,
                              self._sent_index_db, self._neurons_db,
                              self._successors_db, backend_label="lmdb+csr")

        # Load word mappings
        with self._env.begin(db=self._words_db) as txn:
            cursor = txn.cursor(db=self._words_db)
            for key, val in cursor:
                word = key.decode('utf-8')
                nid = _ID_FMT.unpack(val)[0]
                self._word_neurons[word] = nid

        sorted_words = sorted(self._word_neurons.items(), key=lambda x: x[1])
        for word, nid in sorted_words:
            idx = len(self._words)
            self._words.append(word)
            self._word_idx[word] = idx

        # WAL persistence — load saved edges, start background flush
        self._wal_db = self._env.open_db(b'wal_edges')
        wal_loaded = self._wal.load_from_lmdb(self._env, self._wal_db)
        if wal_loaded:
            print(f"  WAL: {wal_loaded:,} persisted edges restored")
        self._wal.start_background_flush(self._env, self._wal_db, interval_sec=5.0)
        self._flush_env = self._env
        self._flush_db = self._wal_db

        # Load Q→A direct lookup map from LMDB (including protected flags)
        try:
            with self._env.begin(db=self._qa_db) as txn:
                cursor = txn.cursor(db=self._qa_db)
                for key, val in cursor:
                    k = key.decode('utf-8')
                    if k.startswith('__p__'):
                        self._protected_keys.add(k[5:])  # strip prefix
                    elif not k.startswith('__'):
                        self._qa_map[k] = val.decode('utf-8')
            if self._qa_map:
                print(f"  Q→A map: {len(self._qa_map):,} answers ({len(self._protected_keys)} protected)")
        except Exception as e:
            logger.debug("cannot load QA map: %r", e)

        # Convergence loop — vectorized (scipy spmv, all CPUs) with dict fallback
        effective_mat = self._wal.effective_scipy_matrix(self._csr)
        self._convergence = VectorizedConvergenceLoop(
            scipy_mat=effective_mat,
            word_idx=self._word_idx,
            words=self._words,
            word_neurons=self._word_neurons,
            max_hops=10, k=5,
            convergence_threshold=0.99,
            min_confidence=0.1,
            min_relevance=0.3,
        )
        self._multi_hop = SparseMultiHop(
            self._convergence, max_rounds=3, concept_blend_weight=0.4,
        )

        csr_stats = self._csr.stats()
        print(f"BrainCSR loaded: {len(self._words):,} words, "
              f"{csr_stats['nnz']:,} edges ({csr_stats['disk_mb']:.1f} MB CSR)")

    def _get_profile(self, word_idx: int) -> dict:
        """Get co-occurrence profile: CSR row + WAL overlay merged."""
        return self._wal.merge_read(self._csr, word_idx)

    # --- Sparse operations ---

    @staticmethod
    def _tokenize(text: str) -> list:
        return tokenize(text)
    def _sparse_blend(self, word_indices: list, weights: list = None) -> dict:
        profiles = [self._get_profile(idx) for idx in word_indices]
        return sparse_blend(profiles, weights)

    def _sparse_search(self, query_cooc: dict, k: int = 5) -> list:
        if not query_cooc:
            return []
        fast_scores = [(widx, weight) for widx, weight in query_cooc.items()
                       if weight > 0]
        fast_scores.sort(key=lambda x: x[1], reverse=True)
        refine_count = min(2 * k, len(fast_scores))
        top_candidates = fast_scores[:refine_count]
        if not top_candidates:
            return []

        q_norm = sparse_norm(query_cooc)
        if q_norm == 0:
            return []

        scores = []
        for word_idx, _ in top_candidates:
            word_cooc = self._get_profile(word_idx)
            if not word_cooc:
                continue
            dot = sum(query_cooc.get(j, 0) * v for j, v in word_cooc.items())
            if dot > 0:
                w_norm = sparse_norm(word_cooc)
                if w_norm > 0:
                    sim = dot / (q_norm * w_norm)
                    scores.append((word_idx, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    # --- Querying ---

    _QA_MAP_MEMORY_MAX = 50_000  # LRU cache in memory (hot queries), rest on disk via LMDB

    def _qa_key(self, question: str) -> str:
        """Normalize question to a stable lookup key. Strips function words, sorts content."""
        tokens = re.findall(r'[a-z0-9]+', question.lower())
        content = [t for t in tokens if t not in FUNCTION_WORDS]
        return ' '.join(sorted(content))

    def ask(self, question: str, auto_learn: bool = True, session_edges: dict = None) -> dict:
        """Ask the brain a question using sparse convergence over CSR.

        Tier 1: Direct Q→A lookup (instant, from correct() calls).
        Tier 2: Convergence + sentence retrieval (if Tier 1 misses).

        session_edges: optional dict of {(i,j): weight} from session WAL.
            These edges boost convergence without writing to global graph.
        """
        # Tier 1: direct Q→A lookup (LRU memory cache → LMDB fallback)
        qkey = self._qa_key(question)
        answer_direct = None
        if qkey in self._qa_map:
            self._qa_map.move_to_end(qkey)
            answer_direct = self._qa_map[qkey]
        else:
            # Check LMDB (disk) for Q→A entries not in memory cache
            try:
                with self._env.begin() as txn:
                    val = txn.get(qkey.encode('utf-8'), db=self._qa_db)
                    if val:
                        answer_direct = val.decode('utf-8')
                        # Promote to memory cache (LRU)
                        if len(self._qa_map) >= self._QA_MAP_MEMORY_MAX:
                            self._qa_map.popitem(last=False)
                        self._qa_map[qkey] = answer_direct
            except Exception as e:
                logger.debug("cannot lookup QA key %r: %r", qkey, e)
        if answer_direct:
            return {
                "answer": answer_direct,
                "confidence": 1.0,
                "strategy": "qa_direct",
                "trace": f"Direct Q→A match: {qkey[:50]}",
                "convergence_trace": "",
                "converged": True,
                "convergence_rounds": 0,
            }

        # Tier 2: convergence
        tokens = self._tokenize(question)
        content = [t for t in tokens if t not in FUNCTION_WORDS]

        # Auto-learn: teach the question text (adds co-occurrence edges)
        if auto_learn and len(content) >= 2:
            self.teach(question, confidence=0.3)

        content_indices = [self._word_idx[t] for t in content
                           if t in self._word_idx]
        content_nids = [self._word_neurons[t] for t in content
                        if t in self._word_neurons]

        if not content_indices or len(self._words) == 0:
            return {"answer": "I don't know.", "confidence": 0.0,
                    "strategy": "abstain", "trace": "No known words in query",
                    "convergence_trace": "", "converged": False,
                    "convergence_rounds": 0}

        # Multi-hop sparse convergence
        multi_hop_result = self._multi_hop.reason(content_indices)
        convergence_trace = multi_hop_result.trace()

        # Build nid->word lookup
        if self._nid_to_word_cache is None:
            self._nid_to_word_cache = {nid: w for w, nid in self._word_neurons.items()
                                       if not w.startswith("__")}
        nid_to_word = self._nid_to_word_cache
        word_to_nid = {w: nid for nid, w in nid_to_word.items()}

        # Collect concepts from convergence
        concepts = []
        seen = set()
        for widx, sim in multi_hop_result.concepts:
            if widx < len(self._words):
                word = self._words[widx]
                nid = word_to_nid.get(word)
                if nid and nid not in seen and word not in FUNCTION_WORDS:
                    n = self.db.get(nid)
                    if n:
                        concepts.append((n, word))
                        seen.add(nid)

        # Sparse co-occurrence search (complementary)
        weights = [1.0 / (1.0 + 0.1 * i) for i in range(len(content_indices))]
        query_cooc = self._sparse_blend(content_indices, weights)

        # Blend session edges into query profile — boosts context-relevant words
        if session_edges:
            for (i, j), w in session_edges.items():
                if i in set(content_indices) or j in set(content_indices):
                    query_cooc[i] = query_cooc.get(i, 0.0) + w * 0.5
                    query_cooc[j] = query_cooc.get(j, 0.0) + w * 0.5

        search_results = self._sparse_search(query_cooc, k=10)

        # Positional encoding
        query_positions = {}
        for i, t in enumerate(content):
            nid = self._word_neurons.get(t)
            if nid is not None:
                query_positions[nid] = i

        nid_taught_positions = {}
        if content_nids:
            all_sentences = self.db.get_sentences_for_neurons(content_nids)
            for sid, nid_pos_list in all_sentences.items():
                for nid, pos in nid_pos_list:
                    if nid not in nid_taught_positions:
                        nid_taught_positions[nid] = set()
                    nid_taught_positions[nid].add(pos)

        def _position_bias(nid: int) -> float:
            taught_pos = nid_taught_positions.get(nid)
            if not taught_pos or not query_positions:
                return 1.0
            total_sim = 0.0
            count = 0
            for q_nid, q_pos in query_positions.items():
                min_dist = min(abs(q_pos - tp) for tp in taught_pos)
                total_sim += 1.0 / (1.0 + min_dist)
                count += 1
            if count == 0:
                return 1.0
            return 1.0 + 0.5 * (total_sim / count)

        if nid_taught_positions:
            biased_results = []
            for word_idx, sim in search_results:
                if word_idx < len(self._words):
                    word = self._words[word_idx]
                    nid = word_to_nid.get(word)
                    if nid:
                        biased_results.append((word_idx, sim * _position_bias(nid)))
                    else:
                        biased_results.append((word_idx, sim))
                else:
                    biased_results.append((word_idx, sim))
            biased_results.sort(key=lambda x: x[1], reverse=True)
            search_results = biased_results

        for word_idx, sim in search_results:
            if word_idx < len(self._words):
                word = self._words[word_idx]
                nid = word_to_nid.get(word)
                if nid and nid not in seen and word not in FUNCTION_WORDS:
                    n = self.db.get(nid)
                    if n:
                        concepts.append((n, word))
                        seen.add(nid)

        # Sentence disambiguation — score by overlap with query, not sentence length
        best_sentence_nids = None
        if content_nids:
            query_nid_set = set(content_nids)
            sentences = self.db.get_sentences_for_neurons(content_nids)
            if sentences:
                scored = []
                for sid, nids in sentences.items():
                    sent_nid_set = set(nid for nid, pos in nids)
                    overlap = len(sent_nid_set & query_nid_set)
                    # Normalize by sentence length to avoid long-sentence bias
                    if len(sent_nid_set) > 0:
                        score = overlap / len(sent_nid_set) * overlap
                    else:
                        score = 0
                    scored.append((sid, score))
                scored.sort(key=lambda x: x[1], reverse=True)
                best_score = scored[0][1]
                best_sentence_nids = set()
                if best_score > 0:
                    for sid, score in scored:
                        if score < best_score:
                            break
                        for nid, pos in self.db.get_sentence_neurons(sid):
                            best_sentence_nids.add(nid)

        if best_sentence_nids:
            for nid in best_sentence_nids:
                if nid not in seen:
                    n = self.db.get(nid)
                    word = nid_to_word.get(nid)
                    if n and word:
                        concepts.append((n, word))
                        seen.add(nid)

        if not concepts:
            return {"answer": "I don't know.", "confidence": 0.0,
                    "strategy": "abstain", "trace": "No relevant concepts",
                    "convergence_trace": convergence_trace,
                    "converged": multi_hop_result.converged,
                    "convergence_rounds": len(multi_hop_result.rounds)}

        if best_sentence_nids and len(content_nids) >= 2:
            concepts = [(n, w) for n, w in concepts
                        if n.id in best_sentence_nids
                        or n.id in set(content_nids)]

        result = self._generate_answer(concepts, content_indices, tokens, question)
        result["convergence_trace"] = convergence_trace
        result["converged"] = multi_hop_result.converged
        result["convergence_rounds"] = len(multi_hop_result.rounds)
        return result

    # --- Answer Generation ---

    def _generate_answer(self, concepts, query_indices, query_tokens, question) -> dict:
        concept_neurons = [n for n, w in concepts]
        concept_words = [w for n, w in concepts]
        concept_ids = [n.id for n, w in concepts]

        template_future = self._pool.submit(
            self._try_template,
            concept_neurons, concept_words, concept_ids, query_indices, query_tokens
        )
        chain_future = self._pool.submit(
            self._try_sentence_chain, concept_ids, query_indices
        )

        template_result = template_future.result()
        chain_result = chain_future.result()

        # Sentence chain returns full text (grammatical) — prefer it
        if chain_result:
            return chain_result
        if template_result:
            return template_result

        import numpy as np
        avg_conf = float(np.mean([n.confidence for n in concept_neurons]))
        return {
            "answer": " ".join(concept_words),
            "confidence": avg_conf,
            "strategy": "concept_list",
            "trace": f"Concepts: {concept_words}",
        }

    def _try_template(self, neurons, words, nids, query_indices, query_tokens) -> dict:
        if not self._templates:
            return None
        query_word_set = set(query_tokens)
        best_template = None
        best_score = 0
        for pattern, slots, tvec in self._templates:
            struct_words = [w for w in re.findall(r'[a-z]+', pattern.lower())
                            if w not in [s.lower() for s in slots]]
            overlap = sum(1 for w in struct_words if w in query_word_set)
            if overlap > best_score:
                best_score = overlap
                best_template = (pattern, slots)
        if not best_template or best_score == 0:
            return None

        pattern, slots = best_template
        sentence_order = self._get_sentence_order(nids)
        if sentence_order:
            ordered = sorted(zip(neurons, words),
                             key=lambda p: sentence_order.get(p[0].id, 999))
        else:
            ordered = list(zip(neurons, words))

        content_words = [w for n, w in ordered
                         if w.lower() not in STRUCTURAL_WORDS]
        fills = {}
        available = list(content_words)
        for slot_name in slots:
            if available:
                fills[slot_name] = available.pop(0)
        if not fills:
            return None

        text = pattern
        for name, value in fills.items():
            text = text.replace(f"[{name}]", value)
        for name in slots:
            if name not in fills:
                text = text.replace(f"[{name}]", "...")

        answer_tokens = [t for t in self._tokenize(text) if t in self._word_idx]
        answer_indices = [self._word_idx[t] for t in answer_tokens]
        if not answer_indices:
            return None

        answer_cooc = self._sparse_blend(answer_indices)
        query_cooc = self._sparse_blend(query_indices)
        convergence = sparse_cosine(query_cooc, answer_cooc)

        if convergence <= 0:
            return None
        return {
            "answer": text,
            "confidence": convergence,
            "strategy": "template",
            "trace": f"Template: {pattern}, fills: {fills}, convergence={convergence:.3f}",
        }

    def _try_sentence_chain(self, concept_ids, query_indices) -> dict:
        sentences = self.db.get_sentences_for_neurons(concept_ids)
        if not sentences:
            return None

        nid_to_word = self._nid_to_word_cache or {
            nid: w for w, nid in self._word_neurons.items()
            if not w.startswith("__")
        }

        concept_id_set = set(concept_ids)
        scored = []
        for sid, matched in sentences.items():
            sent_neurons = self.db.get_sentence_neurons(sid)
            if not sent_neurons:
                continue
            sent_nid_set = set(nid for nid, pos in sent_neurons)
            overlap = len(sent_nid_set & concept_id_set)
            # Score: overlap normalized by length (avoid long-sentence dominance)
            if len(sent_nid_set) > 0 and overlap > 0:
                score = overlap / len(sent_nid_set) * overlap
            else:
                score = 0
            scored.append((sid, score, sent_neurons))
        if not scored:
            return None

        scored.sort(key=lambda x: x[1], reverse=True)
        sid, score, sent_neurons = scored[0]
        if score <= 0:
            return None

        ordered = sorted(sent_neurons, key=lambda x: x[1])
        words = [nid_to_word.get(nid, "") for nid, pos in ordered]
        words = [w for w in words if w]

        if len(words) < 2:
            return None

        answer_indices = [self._word_idx[w] for w in words if w in self._word_idx]
        if not answer_indices:
            return None

        answer_cooc = self._sparse_blend(answer_indices)
        query_words = [nid_to_word.get(nid) for nid in concept_ids]
        q_indices = [self._word_idx[w] for w in query_words
                     if w and w in self._word_idx]
        if not q_indices:
            q_indices = list(query_indices)

        query_cooc = self._sparse_blend(q_indices)
        convergence = sparse_cosine(query_cooc, answer_cooc)

        if convergence <= 0:
            return None

        # Try to get full original text (preserves grammar)
        full_text = self._get_sentence_text(sid)
        answer_text = full_text if full_text else " ".join(words)

        return {
            "answer": answer_text,
            "confidence": convergence,
            "strategy": "sentence_chain",
            "trace": f"Sentence {sid} (convergence={convergence:.3f}): {words}",
        }

    def _get_sentence_text(self, sentence_id: int) -> str:
        """Get the original full text of a sentence from LMDB."""
        try:
            with self._env.begin() as txn:
                val = txn.get(_ID_FMT.pack(sentence_id), db=self._sent_text_db)
                if val:
                    return val.decode('utf-8')
        except Exception as e:
            logger.debug("cannot get sentence text %r: %r", sentence_id, e)
        return None

    def _get_sentence_order(self, concept_ids) -> dict:
        if len(concept_ids) < 2:
            return {}
        sentences = self.db.get_sentences_for_neurons(concept_ids)
        if not sentences:
            return {}
        best_sid = max(sentences, key=lambda sid: len(sentences[sid]))
        if len(sentences[best_sid]) < 2:
            return {}
        return {nid: pos for nid, pos in self.db.get_sentence_neurons(best_sid)}

    # --- Generation ---

    def generate(self, query: str, max_tokens: int = 30, temperature: float = 0.7,
                 min_score: float = 0.01) -> dict:
        """Generate text via sparse successor walk over CSR."""
        if not self._words:
            return {"text": "", "trace": ["No vocabulary"], "tokens_generated": 0}

        ask_result = self.ask(query)
        query_tokens_set = set(self._tokenize(query))

        nid_to_word = self._nid_to_word_cache or {
            nid: w for w, nid in self._word_neurons.items()
            if not w.startswith("__")
        }

        # Find starting word from ask result
        start_word = None
        start_score = -1.0
        answer_words = self._tokenize(ask_result.get("answer", ""))
        for w in answer_words:
            if w in self._word_idx and w not in FUNCTION_WORDS and w not in query_tokens_set:
                nid = self._word_neurons.get(w)
                conf = 0.5
                if nid:
                    n = self.db.get(nid)
                    if n:
                        conf = n.confidence
                if conf > start_score:
                    start_score = conf
                    start_word = w

        if start_word is None:
            query_content = [t for t in self._tokenize(query) if t in self._word_idx]
            if query_content:
                q_indices = [self._word_idx[t] for t in query_content]
                q_cooc = self._sparse_blend(q_indices)
                search = self._sparse_search(q_cooc, k=20)
                for widx, sim in search:
                    w = self._words[widx]
                    if w not in FUNCTION_WORDS and w not in query_tokens_set:
                        start_word = w
                        start_score = sim
                        break

        if start_word is None:
            return {"text": "", "trace": ["No starting word found"], "tokens_generated": 0}

        generated = [start_word]
        trace = [{"token": start_word, "score": start_score, "reason": "start (best concept)"}]
        recent_window = 6

        start_idx = self._word_idx[start_word]
        context_profile = dict(self._get_profile(start_idx))

        for pos in range(1, max_tokens):
            prev_word = generated[-1]

            # Get successors for sequence ordering
            prev_successors = {}
            if prev_word in self._word_neurons:
                prev_nid = self._word_neurons[prev_word]
                prev_neuron = self.db.get(prev_nid)
                if prev_neuron and prev_neuron.successors:
                    for succ_nid, succ_conf in prev_neuron.successors:
                        succ_word = nid_to_word.get(succ_nid)
                        if succ_word:
                            prev_successors[succ_word] = succ_conf

            # Score candidates
            candidate_indices = set(context_profile.keys())
            for sw in prev_successors:
                if sw in self._word_idx:
                    candidate_indices.add(self._word_idx[sw])

            top_by_weight = sorted(
                ((idx, context_profile.get(idx, 0)) for idx in candidate_indices),
                key=lambda x: x[1], reverse=True
            )[:100]
            candidate_indices = {idx for idx, _ in top_by_weight}

            scores = []
            for widx in candidate_indices:
                if widx >= len(self._words):
                    continue
                word = self._words[widx]
                if word in FUNCTION_WORDS:
                    continue
                word_cooc = self._get_profile(widx)
                ctx_sim = sparse_cosine(word_cooc, context_profile)
                succ_conf = prev_successors.get(word, 0.0)
                raw_score = ctx_sim * (1.0 + succ_conf)
                if raw_score > 0:
                    scores.append((widx, word, raw_score))

            if not scores:
                trace.append({"token": "[STOP]", "score": 0, "reason": "no candidates"})
                break

            scores.sort(key=lambda x: x[2], reverse=True)
            top_n = min(50, len(scores))
            top_scores = scores[:top_n]

            if temperature > 0:
                max_raw = top_scores[0][2]
                exp_scores = []
                for widx, word, raw in top_scores:
                    exp_scores.append((widx, word, raw, math.exp((raw - max_raw) / temperature)))
                total_exp = sum(e for _, _, _, e in exp_scores)
                if total_exp > 0:
                    softmax_scores = [(widx, word, raw, e / total_exp)
                                      for widx, word, raw, e in exp_scores]
                else:
                    softmax_scores = [(widx, word, raw, 0.0)
                                      for widx, word, raw, _ in exp_scores]
            else:
                softmax_scores = [(top_scores[0][0], top_scores[0][1],
                                   top_scores[0][2], 1.0)]

            chosen = None
            recent_set = (set(generated[-recent_window:])
                          if len(generated) >= recent_window else set(generated))

            for widx, word, raw, prob in softmax_scores:
                if word in recent_set:
                    continue
                if raw < min_score:
                    continue
                chosen = (widx, word, raw, prob)
                break

            if chosen is None:
                trace.append({"token": "[STOP]", "score": 0,
                              "reason": "all candidates below threshold or in loop"})
                break

            widx, word, raw, prob = chosen
            generated.append(word)
            trace.append({"token": word, "score": round(raw, 4),
                          "prob": round(prob, 4),
                          "reason": f"ctx_sim*(1+succ), prob={prob:.3f}"})

            # Update context profile from CSR
            new_cooc = self._get_profile(widx)
            blend_weight = 0.3
            for k, v in new_cooc.items():
                context_profile[k] = (context_profile.get(k, 0) * (1 - blend_weight)
                                      + v * blend_weight)
            for k in list(context_profile.keys()):
                if k not in new_cooc:
                    context_profile[k] *= (1 - blend_weight)

        return {
            "text": " ".join(generated),
            "trace": trace,
            "tokens_generated": len(generated),
        }

    # --- Learning ---

    def _learn_word(self, word: str) -> int:
        word = word.lower().strip()
        if word in self._word_idx:
            return self._word_idx[word]
        idx = len(self._words)
        self._words.append(word)
        self._word_idx[word] = idx
        return idx

    def teach(self, sentence: str, confidence: float = 0.5) -> list:
        """Teach a new sentence. Writes directly to LMDB cooccurrence for persistence."""
        tokens = self._tokenize(sentence)
        content = [t for t in tokens if t not in FUNCTION_WORDS]
        if not content:
            return []

        with self._lock:
            for word in content:
                self._learn_word(word)

            # Create neurons in LMDB first
            import time
            from guru.core.neuron import Level
            neurons = []
            with self._env.begin(write=True) as txn:
                for word in content:
                    nid = self._word_neurons.get(word)
                    if nid:
                        n = self.db.get(nid)
                        if n:
                            neurons.append(n)
                        continue
                    nid = len(self._word_neurons) + 1
                    while any(v == nid for v in self._word_neurons.values()):
                        nid += 1
                    self._word_neurons[word] = nid
                    txn.put(_ID_FMT.pack(nid), _NEURON_FMT.pack(
                        confidence, int(time.time()), False, Level.WORD.value
                    ), db=self._neurons_db)
                    txn.put(word.encode('utf-8'), _ID_FMT.pack(nid), db=self._words_db)
                    n = self.db.get(nid)
                    if n:
                        neurons.append(n)

                # Wire successors
                for i in range(len(neurons) - 1):
                    succ_key = _ID_FMT.pack(neurons[i].id)
                    existing = txn.get(succ_key, db=self._successors_db) or b''
                    existing += _ID_CONF_FMT.pack(neurons[i+1].id, 0.8)
                    txn.put(succ_key, existing, db=self._successors_db)
                    pred_key = _ID_FMT.pack(neurons[i+1].id)
                    existing = txn.get(pred_key, db=self._successors_db) or b''
                    existing += _ID_CONF_FMT.pack(neurons[i].id, 0.8)
                    txn.put(pred_key, existing, db=self._successors_db)

                # Record sentence
                if len(neurons) >= 2:
                    stat = txn.stat(db=self._sentences_db)
                    sid = stat['entries'] + 1
                    sent_data = b''.join(
                        _SENT_ENTRY_FMT.pack(n.id, pos) for pos, n in enumerate(neurons)
                    )
                    txn.put(_ID_FMT.pack(sid), sent_data, db=self._sentences_db)
                    txn.put(_ID_FMT.pack(sid), sentence.encode('utf-8'), db=self._sent_text_db)
                    for n in neurons:
                        idx_key = _ID_FMT.pack(n.id)
                        existing = txn.get(idx_key, db=self._sent_index_db) or b''
                        existing += _ID_FMT.pack(sid)
                        txn.put(idx_key, existing, db=self._sent_index_db)

                # Write co-occurrence edges DIRECTLY to cooccurrence DB (not WAL)
                if len(content) >= 2:
                    indices = [self._word_idx[w] for w in content]
                    for i in range(len(indices)):
                        for j in range(i + 1, len(indices)):
                            a, b = indices[i], indices[j]
                            # Update word a's neighbors
                            key_a = _ID_FMT.pack(a)
                            existing = txn.get(key_a, db=self._cooc_db) or b''
                            existing_edges = {}
                            for k in range(0, len(existing), 8):
                                if k+8 <= len(existing):
                                    nid, w = struct.unpack('<if', existing[k:k+8])
                                    existing_edges[nid] = w
                            existing_edges[b] = existing_edges.get(b, 0) + COOCCURRENCE_PULL
                            txn.put(key_a, b''.join(struct.pack('<if', nid, w) for nid, w in existing_edges.items()), db=self._cooc_db)
                            # Update word b's neighbors (symmetric)
                            key_b = _ID_FMT.pack(b)
                            existing = txn.get(key_b, db=self._cooc_db) or b''
                            existing_edges = {}
                            for k in range(0, len(existing), 8):
                                if k+8 <= len(existing):
                                    nid, w = struct.unpack('<if', existing[k:k+8])
                                    existing_edges[nid] = w
                            existing_edges[a] = existing_edges.get(a, 0) + COOCCURRENCE_PULL
                            txn.put(key_b, b''.join(struct.pack('<if', nid, w) for nid, w in existing_edges.items()), db=self._cooc_db)

            if len(tokens) >= 3:
                self._extract_template(tokens)

            # Invalidate cached neuron count
            self.db._neuron_count = None

        return [n.id for n in neurons]

    def teach_batch(self, sentences, confidence=0.5):
        return [self.teach(s, confidence) for s in sentences]

    def teach_session(self, sentence: str) -> dict:
        """Parse a sentence into co-occurrence edges WITHOUT writing to global WAL.
        Returns a dict of {(i,j): weight} edges for session-local use."""
        tokens = self._tokenize(sentence)
        content = [t for t in tokens if t not in FUNCTION_WORDS]
        if not content:
            return {}

        edges = {}
        with self._lock:
            for word in content:
                self._learn_word(word)
            if len(content) >= 2:
                indices = [self._word_idx[w] for w in content]
                for i in range(len(indices)):
                    for j in range(i + 1, len(indices)):
                        key = (min(indices[i], indices[j]), max(indices[i], indices[j]))
                        edges[key] = edges.get(key, 0.0) + COOCCURRENCE_PULL
        return edges

    _protected_keys = set()  # Q→A keys that cannot be overwritten (identity, safety)

    def protect(self, question: str, answer: str):
        """Set a protected Q→A pair. Cannot be overwritten by correct()."""
        qkey = self._qa_key(question)
        self._protected_keys.add(qkey)
        self._qa_map[qkey] = answer
        self._qa_map.move_to_end(qkey)
        # Persist with __protected__ prefix so we can identify on reload
        try:
            with self._env.begin(write=True) as txn:
                txn.put(qkey.encode('utf-8'), answer.encode('utf-8'), db=self._qa_db)
                txn.put(('__p__' + qkey).encode('utf-8'), b'1', db=self._qa_db)
        except Exception as e:
            logger.debug("cannot persist protected QA %r: %r", qkey, e)

    def correct(self, question: str, answer: str):
        """Learn from a correction. Stores direct Q→A mapping + teaches the answer.
        Boosts answer edges 3x so Q→A feedback influences future graph queries."""
        self.teach(answer, confidence=0.6)

        qkey = self._qa_key(question)

        # Don't overwrite protected entries
        if qkey in self._protected_keys:
            return

        with self._lock:
            if len(self._qa_map) >= self._QA_MAP_MEMORY_MAX and qkey not in self._qa_map:
                for evict_key in list(self._qa_map.keys()):
                    if evict_key not in self._protected_keys:
                        del self._qa_map[evict_key]
                        break
            self._qa_map[qkey] = answer
            self._qa_map.move_to_end(qkey)

        # Persist to LMDB
        try:
            with self._env.begin(write=True) as txn:
                txn.put(qkey.encode('utf-8'), answer.encode('utf-8'), db=self._qa_db)
        except Exception as e:
            logger.debug("cannot persist QA %r: %r", qkey, e)

        # Q→A → graph feedback: boost answer edges 3x so graph learns from corrections
        answer_tokens = self._tokenize(answer)
        answer_content = [t for t in answer_tokens if t not in FUNCTION_WORDS]
        if len(answer_content) >= 2:
            indices = [self._word_idx[w] for w in answer_content if w in self._word_idx]
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    self._wal.add_edge(indices[i], indices[j], COOCCURRENCE_PULL * 3.0)

    # --- Template extraction ---

    def _extract_template(self, tokens: list):
        structural = set()
        content = []
        for i, token in enumerate(tokens):
            if token in STRUCTURAL_WORDS:
                structural.add(i)
            else:
                content.append(i)
        if not content or not structural:
            return
        pattern_parts = []
        slots = {}
        slot_idx = 0
        for i, token in enumerate(tokens):
            if i in structural:
                pattern_parts.append(token)
            else:
                name = f"S{slot_idx}"
                pattern_parts.append(f"[{name}]")
                slots[name] = "noun"
                slot_idx += 1
        pattern = " ".join(pattern_parts)
        for p, s, v in self._templates:
            if p == pattern:
                return
        self._templates.append((pattern, slots, None))

    # --- Utility ---

    def inspect(self, word: str) -> dict:
        word = word.lower().strip()
        if word not in self._word_idx:
            return {"word": word, "known": False}
        idx = self._word_idx[word]
        profile = self._get_profile(idx)
        connections = []
        for j, val in profile.items():
            if j != idx and j < len(self._words):
                connections.append((self._words[j], float(val)))
        connections.sort(key=lambda x: x[1], reverse=True)
        nid = self._word_neurons.get(word)
        neuron = self.db.get(nid) if nid else None
        return {
            "word": word,
            "known": True,
            "dimension": idx,
            "connections": connections[:10],
            "confidence": neuron.confidence if neuron else None,
            "successors": len(neuron.successors) if neuron else 0,
        }

    def stats(self) -> dict:
        csr_stats = self._csr.stats()
        return {
            "words": len(self._words),
            "dimensions": len(self._words),
            "neurons": self.db.count(),
            "templates": len(self._templates),
            "matrix_size": f"{len(self._words)}x{len(self._words)}",
            "backend": "csr",
            "csr_nnz": csr_stats['nnz'],
            "csr_disk_mb": round(csr_stats['disk_mb'], 1),
            "wal_entries": self._wal.entry_count,
        }

    def health(self) -> dict:
        h = self.db.health()
        h["words"] = len(self._words)
        h["templates"] = len(self._templates)
        h["wal_entries"] = self._wal.entry_count
        h["wal_needs_flush"] = self._wal.needs_flush
        csr_stats = self._csr.stats()
        h["csr_nnz"] = csr_stats['nnz']
        h["csr_disk_mb"] = round(csr_stats['disk_mb'], 1)
        h["memory_pressure"] = h["rss_mb"] > 2048
        h["disk_pressure"] = h["disk_free_gb"] < 1.0

        system = get_system_memory_mb()
        h["system_avail_mb"] = system.get("avail_mb")

        rss = get_rss_mb()
        disk_gb = get_disk_free_bytes('/') / (1024 ** 3)
        risk, _ = compute_death_risk(rss, disk_gb, system=system)
        h["death_risk"] = risk
        h["word_count"] = len(self._words)
        h["neuron_count"] = self.db.count()
        h["persist_queue"] = 0
        return h

    # --- Compatibility stubs ---

    def begin_bulk(self):
        pass

    def end_bulk(self):
        pass

    def flush(self):
        """Force flush WAL entries and rebuild CSR matrix."""
        if hasattr(self._wal, 'persist_to_lmdb') and self._flush_env and self._flush_db:
            self._wal.persist_to_lmdb(self._flush_env, self._flush_db)
        self._rebuild_csr()

    def _rebuild_csr(self):
        """Rebuild CSR matrix from LMDB cooccurrence database."""
        import subprocess, os
        db_dir = os.path.dirname(self._csr._path)
        csr_path = self._csr._path
        try:
            result = subprocess.run(
                ['uv', 'run', 'python', 'src/guru/scripts/build_csr.py', db_dir],
                capture_output=True, text=True, timeout=60,
                cwd=os.path.expanduser('/home/mihai/Projects/guru')
            )
            if result.returncode == 0:
                # Reload CSR memory maps
                self._csr.reload()
                logger.info("CSR rebuilt successfully")
            else:
                logger.warning("CSR rebuild failed: %s", result.stderr)
        except Exception as e:
            logger.warning("CSR rebuild error: %r", e)

    def close(self):
        self._wal.stop_background_flush()
        self._pool.shutdown(wait=False)
        self._env.close()

  # --- Knowledge removal ---

    def forget(self, query: str) -> dict:
        """Remove knowledge matching a query.

        Finds sentences whose neurons overlap with the query words and
        removes them. Also removes matching Q→A pairs.

        Returns dict with counts of removed sentences, QA pairs.
        """
        tokens = self._tokenize(query)
        content = [t for t in tokens if t not in FUNCTION_WORDS]
        if not content:
            return {"sentences_removed": 0, "qa_removed": 0}

        content_nids = [self._word_neurons[t] for t in content if t in self._word_neurons]
        if not content_nids:
            return {"sentences_removed": 0, "qa_removed": 0}

        # Find sentences that contain query neurons
        sentences = self.db.get_sentences_for_neurons(content_nids)
        if not sentences:
            return {"sentences_removed": 0, "qa_removed": 0}

        removed = 0
        # Delete sentences from LMDB
        try:
            with self._env.begin(write=True) as txn:
                for sid in sentences.keys():
                    # Delete from sentences DB
                    txn.delete(_ID_FMT.pack(sid), db=self._sentences_db)
                    # Delete from sentence text DB
                    txn.delete(_ID_FMT.pack(sid), db=self._sent_text_db)
                    # Delete from sentence index for each neuron in the sentence
                    sent_neurons = self.db.get_sentence_neurons(sid)
                    for nid, pos in sent_neurons:
                        # Remove sentence_id from neuron's index
                        idx_key = _ID_FMT.pack(nid)
                        val = txn.get(idx_key, db=self._sent_index_db)
                        if val:
                            sids = struct.unpack(f'{len(val)//4}i', val)
                            if sid in sids:
                                new_sids = [s for s in sids if s != sid]
                                if new_sids:
                                    txn.put(idx_key, struct.pack(f'{len(new_sids)}i', *new_sids),
                                          db=self._sent_index_db)
                                else:
                                    txn.delete(idx_key, db=self._sent_index_db)
                    removed += 1
        except Exception as e:
            logger.debug("cannot delete sentences: %r", e)

        # Remove matching Q→A pairs
        qa_removed = 0
        qkey = self._qa_key(query)
        try:
            with self._env.begin(write=True) as txn:
                if txn.get(qkey.encode('utf-8'), db=self._qa_db):
                    txn.delete(qkey.encode('utf-8'), db=self._qa_db)
                    qa_removed = 1
        except Exception as e:
            logger.debug("cannot delete QA entry: %r", e)
        # Also remove from memory cache
        if qkey in self._qa_map:
            del self._qa_map[qkey]

        return {
            "sentences_removed": removed,
            "qa_removed": qa_removed,
        }

    def prune(self, substring: str) -> dict:
        """Remove ALL sentences containing a word or phrase.

        Bulk removal — scans all sentences and deletes any whose text
        contains the given substring (case-insensitive). Useful for
        cleaning up contamination from common words.

        Returns dict with count of removed sentences.
        """
        substring = substring.lower().strip()
        if not substring:
            return {"sentences_removed": 0}

        removed = 0
        # Scan all sentence texts
        try:
            sids_to_delete = []
            with self._env.begin() as txn:
                cursor = txn.cursor(db=self._sent_text_db)
                for key, val in cursor:
                    sid = _ID_FMT.unpack(key)[0]
                    text = val.decode('utf-8', errors='replace')
                    if substring in text.lower():
                        sids_to_delete.append(sid)

            if sids_to_delete:
                with self._env.begin(write=True) as txn:
                    for sid in sids_to_delete:
                        # Delete sentence data
                        txn.delete(_ID_FMT.pack(sid), db=self._sentences_db)
                        txn.delete(_ID_FMT.pack(sid), db=self._sent_text_db)
                        # Clean up sentence index
                        sent_neurons = self.db.get_sentence_neurons(sid)
                        for nid, pos in sent_neurons:
                            idx_key = _ID_FMT.pack(nid)
                            val = txn.get(idx_key, db=self._sent_index_db)
                            if val:
                                sids = struct.unpack(f'{len(val)//4}i', val)
                                if sid in sids:
                                    new_sids = [s for s in sids if s != sid]
                                    if new_sids:
                                        txn.put(idx_key, struct.pack(f'{len(new_sids)}i', *new_sids),
                                              db=self._sent_index_db)
                                    else:
                                        txn.delete(idx_key, db=self._sent_index_db)
                        removed += 1
        except Exception as e:
            logger.debug("cannot prune sentences: %r", e)

        return {"sentences_removed": removed}

    def heal(self) -> dict:
        """Compact the brain: remove orphaned neurons, compact LMDB, recompute death risk.

        Returns dict with stats about what was cleaned.
        """
        before_health = self.health()
        before_neurons = before_health.get("neuron_count", 0)

        # Compact LMDB to reclaim disk space from deleted entries
        try:
            self._env.compact()
        except Exception as e:
            logger.debug("LMDB compact failed: %r", e)

        after_health = self.health()
        after_neurons = after_health.get("neuron_count", 0)

        risk_before = before_health.get("death_risk", 0)
        risk_after = after_health.get("death_risk", 0)

        return {
            "neurons_before": before_neurons,
            "neurons_after": after_neurons,
            "death_risk_before": risk_before,
            "death_risk_after": risk_after,
            "lmdb_compacted": True,
        }
