#!/usr/bin/env python3
"""Remove the worst neurons from the Guru brain.

Scores neurons by:
  - Confidence (lower = worse)
  - Number of successors (fewer = worse)
  - Whether in any sentence (not in sentences = worse)

Removes the bottom N neurons by score, cleans up LMDB, and compacts.
"""

import argparse
import os
import struct
import sys
from collections import defaultdict

import lmdb

from guru.core.logging import get_logger

logger = get_logger(__name__)

_ID_FMT = struct.Struct('<i')
_ID_CONF_FMT = struct.Struct('<if')
_SENT_ENTRY_FMT = struct.Struct('<ii')
_NEURON_FMT = struct.Struct('<fq?b')


def score_neuron(nid, meta_bytes, succ_bytes, sent_ids):
    """Score a neuron. Higher score = worse neuron (candidate for removal).

    Score = (1 - confidence) * 40 + (0 if successors else 30) + (0 if in sentences else 20)
    Range: 0 (good) to 90 (terrible).
    """
    conf, ts, temporal, level = _NEURON_FMT.unpack(meta_bytes)

    succ_count = len(succ_bytes) // _ID_CONF_FMT.size if succ_bytes else 0
    in_sentences = len(sent_ids) > 0 if sent_ids else False

    # Low confidence = bad
    score = (1.0 - conf) * 40
    # No successors = bad (orphaned)
    if succ_count == 0:
        score += 30
    # Not in any sentence = bad (floating neuron)
    if not in_sentences:
        score += 20

    return score


def main():
    parser = argparse.ArgumentParser(description="Remove worst neurons from Guru brain")
    parser.add_argument("--db", default=os.path.expanduser("~/nexus-brain"),
                       help="Path to brain database directory")
    parser.add_argument("--n", type=int, default=100000,
                       help="Number of worst neurons to remove (default: 100000)")
    parser.add_argument("--dry-run", action="store_true",
                       help="Show what would be removed without actually removing")
    args = parser.parse_args()

    lmdb_path = os.path.join(args.db, 'brain.lmdb')
    if not os.path.exists(lmdb_path):
        print(f"Error: No brain.lmdb at {lmdb_path}")
        sys.exit(1)

    print(f"Opening brain at {args.db}...")
    env = lmdb.open(lmdb_path, max_dbs=16, readonly=False, map_size=4 * 1024 * 1024 * 1024)

    neurons_db = env.open_db(b'neurons')
    successors_db = env.open_db(b'successors')
    sent_index_db = env.open_db(b'sent_index')
    sentences_db = env.open_db(b'sentences')
    sent_text_db = env.open_db(b'sentence_text')

    # Phase 1: Score all neurons
    print("Phase 1: Scoring neurons...")
    scored = []
    total = 0

    with env.begin() as txn:
        cursor = txn.cursor(db=neurons_db)
        for key, val in cursor:
            nid = _ID_FMT.unpack(key)[0]
            succ_bytes = txn.get(key, db=successors_db)
            sent_data = txn.get(key, db=sent_index_db)
            sent_ids = set()
            if sent_data:
                for i in range(0, len(sent_data), _ID_FMT.size):
                    sent_ids.add(_ID_FMT.unpack(sent_data[i:i+_ID_FMT.size])[0])

            score = score_neuron(nid, val, succ_bytes, sent_ids)
            scored.append((score, nid))
            total += 1

    print(f"  Scored {total:,} neurons")

    # Sort by score descending (worst first)
    scored.sort(key=lambda x: x[0], reverse=True)

    # Show score distribution
    print(f"\nScore distribution (top 20 worst):")
    for score, nid in scored[:20]:
        conf, ts, temporal, level = _NEURON_FMT.unpack(
            env.begin().get(_ID_FMT.pack(nid), db=neurons_db))
        succ_bytes = env.begin().get(_ID_FMT.pack(nid), db=successors_db)
        succ_count = len(succ_bytes) // _ID_CONF_FMT.size if succ_bytes else 0
        print(f"  Score {score:.1f}: nid={nid}, conf={conf:.3f}, successors={succ_count}")

    # Determine how many to remove
    n_to_remove = min(args.n, total)
    to_remove = set(nid for score, nid in scored[:n_to_remove])
    threshold = scored[n_to_remove - 1][0] if n_to_remove > 0 else 0

    print(f"\nPlan: Remove {n_to_remove:,} neurons (score >= {threshold:.1f})")
    print(f"  Neurons with score >= 50: {sum(1 for s, _ in scored if s >= 50):,}")
    print(f"  Neurons with score >= 30: {sum(1 for s, _ in scored if s >= 30):,}")
    print(f"  Neurons with score >= 10: {sum(1 for s, _ in scored if s >= 10):,}")

    if args.dry_run:
        print("\nDry run — no changes made.")
        env.close()
        return

    # Phase 2: Remove neurons
    print(f"\nPhase 2: Removing {len(to_remove):,} neurons...")
    removed = 0

    with env.begin(write=True) as txn:
        # Remove neuron entries
        for nid in to_remove:
            txn.delete(_ID_FMT.pack(nid), db=neurons_db)
            txn.delete(_ID_FMT.pack(nid), db=successors_db)
            removed += 1

        # Clean up sentence index: remove references to deleted neurons
        print("  Cleaning sentence index...")
        cursor = txn.cursor(db=sent_index_db)
        for key, _ in cursor.iternext():
            nid = _ID_FMT.unpack(key)[0]
            if nid in to_remove:
                txn.delete(key, db=sent_index_db)

        # Clean up sentences: remove deleted neurons from sentence data
        print("  Cleaning sentences...")
        empty_sentences = []
        cursor = txn.cursor(db=sentences_db)
        for key, val in cursor.iternext():
            sid = _ID_FMT.unpack(key)[0]
            new_entries = []
            sz = _SENT_ENTRY_FMT.size
            for i in range(0, len(val), sz):
                nid, pos = _SENT_ENTRY_FMT.unpack(val[i:i+sz])
                if nid not in to_remove:
                    new_entries.append((nid, pos))
            if new_entries:
                # Rewrite sentence with only surviving neurons
                new_val = b''.join(_SENT_ENTRY_FMT.pack(nid, pos) for nid, pos in new_entries)
                txn.put(key, new_val, db=sentences_db)
            else:
                empty_sentences.append(sid)

        # Delete empty sentences
        print(f"  Removing {len(empty_sentences):,} empty sentences...")
        for sid in empty_sentences:
            txn.delete(_ID_FMT.pack(sid), db=sentences_db)
            txn.delete(_ID_FMT.pack(sid), db=sent_text_db)

    print(f"  Removed {removed:,} neurons")

    # Phase 3: Compact LMDB
    print("\nPhase 3: Compacting LMDB...")
    try:
        # lmdb's compact() is a module function, not a method
        import lmdb as lmdb_module
        new_env = lmdb_module.compact(env, path=lmdb_path + '.tmp')
        new_env.close()
        # Replace old DB with compacted version
        import shutil
        env.close()
        os.rename(lmdb_path + '.tmp', lmdb_path + '.old')
        os.rename(lmdb_path + '.tmp', lmdb_path)
        print("  LMDB compacted successfully")
    except Exception as e:
        print(f"  Compact failed: {e} (DB still usable, just not compacted)")
        env.close()

    # Phase 4: Report
    remaining = total - removed
    print(f"\nDone!")
    print(f"  Before: {total:,} neurons")
    print(f"  Removed: {removed:,} neurons")
    print(f"  After: {remaining:,} neurons")
    print(f"  Empty sentences removed: {len(empty_sentences):,}")

    env.close()


if __name__ == "__main__":
    main()
