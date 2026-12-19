"""Chunk LongMemEval histories with SAG-Mem's own chunker and keep a shared chunk-text store.

The SQLite BM25 indexes are NOT kept (36 MB per S question, ~360 MB per M question); scale_variants.py
rebuilds each one in RAM. Chunk ids here equal the ids of that rebuilt index (_corpus is deterministic).

Per question (abstention questions skipped):
  results/indexes/scale/<ds>/<qid>.json.gz  question, type, gold labels, chunk id -> text hash / sessions / messages
  results/indexes/scale/texts_<ds>_<shard>.jsonl   hash -> indexed chunk text (for embedding; deduplicated later)

Usage: python scripts/scale_build.py lme_s|lme_m SHARD NSHARDS
"""
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream" / "SAG-Mem-Benchmark"))

from reproduction.experiments.shared.chunk_width import chunk_history  # noqa: E402
from src.backends import sag2_package  # noqa: E402
from src.backends.sag2_adapter import _corpus  # noqa: E402
from src.data.loader import _lme_history, iter_dataset  # noqa: E402

FILES = {"lme_s": ROOT / "data/lme/longmemeval_s_cleaned.json", "lme_m": ROOT / "data/lme/longmemeval_m_cleaned.json"}
OUT = ROOT / "results/indexes/scale"


def text_hash(text):
    return hashlib.sha1(text.encode()).hexdigest()


def main():
    ds, shard, nshards = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = OUT / ds
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    texts = open(OUT / f"texts_{ds}_{shard}.jsonl", "a")
    t0, n = time.time(), 0
    for pos, item in enumerate(iter_dataset(FILES[ds])):
        qid = str(item["question_id"])
        if pos % nshards != shard or qid.endswith("_abs"):
            continue
        meta_path = out / f"{qid}.json.gz"
        if meta_path.exists():
            continue
        history = _lme_history(item)
        chunks = chunk_history(history, 3)
        corpus, mapping = _corpus(chunks, sag2_package.normalize_chunk)
        gold_msgs = sorted(m.id for s, turns in zip(history.sessions, item["haystack_sessions"], strict=True)
                           for m, t in zip(s.messages, turns, strict=True) if t.get("has_answer") is True)
        chunk_meta = {}
        for cid, c in mapping.items():
            h = text_hash(c["indexed_content"])
            if h not in seen:
                seen.add(h)
                texts.write(json.dumps({"h": h, "text": c["indexed_content"]}) + "\n")
            chunk_meta[cid] = {"h": h,
                               "sess": sorted({str(s["session_id"]) for s in c["sources"]}),
                               "msgs": [s["message_id"] for s in c["sources"]],
                               "pos": min(sp["session_position"] for sp in c["message_spans"])}
        meta = {"qid": qid, "type": item["question_type"], "query": str(item["question"]),
                "question_date": str(item.get("question_date") or ""), "digest": history.digest,
                "gold_msgs": gold_msgs, "gold_sessions": sorted(map(str, item.get("answer_session_ids") or [])),
                "sessions": [{"id": str(s.id), "date": s.date_raw} for s in history.sessions],
                "chunks": chunk_meta}
        with gzip.open(meta_path, "wt") as fh:
            json.dump(meta, fh)
        texts.flush()
        n += 1
        print(f"{n} {qid} chunks={len(mapping)} elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
