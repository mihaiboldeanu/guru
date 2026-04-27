"""Shared LMDB reader for sparse brain backends.

Provides neuron, sentence, and successor lookups over LMDB sub-databases.
Used by both BrainCSR and BrainLMDB.
"""

import struct
import numpy as np
from guru.core.neuron import Neuron, Level
from guru.core.system_info import get_rss_mb, get_disk_free_bytes

_ID_FMT = struct.Struct('<i')
_ID_CONF_FMT = struct.Struct('<if')
_SENT_ENTRY_FMT = struct.Struct('<ii')
_NEURON_FMT = struct.Struct('<fq?b')


class LMDBReader:
    """Lightweight reader for LMDB sub-databases.

    Provides: get (neuron), get_sentences_for_neurons, get_sentence_neurons,
    count, health, close. No NeuronDB dependency. No dense vectors.
    """

    def __init__(self, env, sentences_db, sent_index_db,
                 neurons_db, successors_db, backend_label: str = "lmdb"):
        self._env = env
        self._sentences_db = sentences_db
        self._sent_index_db = sent_index_db
        self._neurons_db = neurons_db
        self._successors_db = successors_db
        self._neuron_count = None
        self._backend_label = backend_label

    def get(self, neuron_id: int):
        """Load a single neuron from LMDB. Returns Neuron or None."""
        key = _ID_FMT.pack(neuron_id)
        with self._env.begin() as txn:
            meta_bytes = txn.get(key, db=self._neurons_db)
            if meta_bytes is None:
                return None
            conf, ts, temporal, level = _NEURON_FMT.unpack(meta_bytes)

            succ_bytes = txn.get(key, db=self._successors_db)
            successors = []
            if succ_bytes:
                sz = _ID_CONF_FMT.size
                for i in range(0, len(succ_bytes), sz):
                    sid, sconf = _ID_CONF_FMT.unpack(succ_bytes[i:i+sz])
                    successors.append((sid, sconf))

        return Neuron(
            id=neuron_id,
            vector=np.zeros(1, dtype=np.float32),
            confidence=conf,
            successors=successors,
            predecessors=[],
            timestamp=ts,
            temporal=temporal,
            level=Level(level) if 0 <= level <= 2 else Level.WORD,
        )

    def get_sentences_for_neurons(self, neuron_ids: list) -> dict:
        """Return {sentence_id: [(neuron_id, position), ...]} for sentences
        containing any of the given neuron_ids."""
        if not neuron_ids:
            return {}

        sentences = {}
        with self._env.begin() as txn:
            all_sids = set()
            for nid in neuron_ids:
                data = txn.get(_ID_FMT.pack(nid), db=self._sent_index_db)
                if data:
                    sz = _ID_FMT.size
                    for i in range(0, len(data), sz):
                        all_sids.add(_ID_FMT.unpack(data[i:i+sz])[0])

            for sid in sorted(all_sids):
                data = txn.get(_ID_FMT.pack(sid), db=self._sentences_db)
                if data:
                    entries = []
                    sz = _SENT_ENTRY_FMT.size
                    for i in range(0, len(data), sz):
                        entries.append(_SENT_ENTRY_FMT.unpack(data[i:i+sz]))
                    sentences[sid] = entries

        return sentences

    def get_sentence_neurons(self, sentence_id: int) -> list:
        """Return [(neuron_id, position), ...] for a sentence."""
        with self._env.begin() as txn:
            data = txn.get(_ID_FMT.pack(sentence_id), db=self._sentences_db)
        if not data:
            return []
        entries = []
        sz = _SENT_ENTRY_FMT.size
        for i in range(0, len(data), sz):
            entries.append(_SENT_ENTRY_FMT.unpack(data[i:i+sz]))
        return entries

    def count(self) -> int:
        """Count neurons in the DB."""
        if self._neuron_count is not None:
            return self._neuron_count
        with self._env.begin() as txn:
            stat = txn.stat(db=self._neurons_db)
            self._neuron_count = stat['entries']
        return self._neuron_count

    # --- Compatibility stubs (match NeuronDB interface) ---

    def log_miss(self, question: str, query_vec=None):
        pass

    def begin_batch(self):
        pass

    def end_batch(self):
        pass

    def insert(self, *args, **kwargs):
        raise NotImplementedError("LMDBReader is read-only for neuron inserts")

    def save_word_mapping(self, *args, **kwargs):
        pass

    def update_successors(self, *args, **kwargs):
        pass

    def update_predecessors(self, *args, **kwargs):
        pass

    def record_sentence(self, *args, **kwargs):
        pass

    def resolve_miss_by_query(self, *args, **kwargs):
        pass

    def health(self) -> dict:
        rss = get_rss_mb()
        disk_gb = get_disk_free_bytes('/') / (1024 ** 3)
        return {
            "neurons": self.count(),
            "rss_mb": round(rss, 1),
            "disk_free_gb": round(disk_gb, 2),
            "backend": self._backend_label,
        }

    def close(self):
        pass  # env closed by owner
