"""Export fixed-candidate-pool evidence-selection data (for evaluating / training a selector that replaces JEV).

  python scripts/export_selector_data.py locomo
      -> results/selector_data/locomo/{chunks,questions}.jsonl.gz
  python scripts/export_selector_data.py wiki musique|2wikimultihopqa
      -> results/selector_data/<ds>/{docs,questions}.jsonl.gz

LoCoMo (cat 1 multi-hop + cat 2 temporal, 601 questions with evidence; needs the cached embeddings
written by scripts/locomo_fusion.py). Per question:
  rank.bm25 / rank.dense / rank.rrf   top-200 chunk ids of each ranking (RRF k=60 over BM25 and dense top-500)
  pool.rrf100                          rrf top-100: the default candidate pool (no expansion)
  pool.sag                             the real SAG-Mem run's candidate pool (BM25 top-50 + expansion)
  jev                                  real JEV scores from the run, one dict {chunk_id: score} per JEV round
  sag_real_top20                       the 20 chunks SAG-Mem actually handed to the reader (JEV + DPP)
  gold                                 chunks that contain a LoCoMo evidence message
Chunks are SAG-Mem's own (3 messages, soft 512 BGE tokens); ids are per conversation.

Wiki (HippoRAG 2 pinned 1,000-question subsets: these are TEST sets, never train on them). Per question:
  pool.fus_exp      RRF top-100 + 2 rounds of SAG2 entity expansion seeded with no judge (~290 passages)
  pool.rrf300       RRF top-300 (same budget, no expansion)
  sag2_real_top10   the 10 passages the published SAG2 run returned (JEV + expansion + DPP)
  gold              supporting passages
"""
import gzip
import hashlib
import json
import sqlite3
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "selector_data"
TOP = 200


def write_gz(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def locomo():
    sys.path.insert(0, str(ROOT / "scripts"))
    import locomo_fusion as lf
    chunks_out, q_out = [], []
    with tempfile.TemporaryDirectory(dir="/dev/shm") as workdir:
        for sample in lf.DATA:
            sid = sample["sample_id"]
            history = lf._locomo_history(sample, "text")
            corpus, mapping = lf._corpus(lf.chunk_history(history, lf.MSGS), lf.sag2_package.normalize_chunk)
            view = lf.sag2_package.CorpusIndex(Path(workdir) / f"{sid}.sqlite", corpus, history.digest).query_view()
            cids = sorted(int(c) for c in mapping)
            by_chunk_id, by_msg = {}, defaultdict(set)
            for c, m in mapping.items():
                by_chunk_id[m["chunk_id"]] = int(c)
                for s in m["sources"]:
                    by_msg[s["message_id"]].add(int(c))
                chunks_out.append({"conv": sid, "id": int(c), "session": m["session_id"], "tokens_bge": int(m["token_count"]),
                                   "messages": [s["message_id"] for s in m["sources"]], "text": m["content"]})
            E = np.load(lf.IDX / f"{sid}_{history.digest[:12]}_chunks.f16.npy").astype(np.float32)
            Q = np.load(lf.IDX / f"{sid}_q.f16.npy").astype(np.float32)
            qs = [(f"{sid}:{p}", qa) for p, qa in enumerate(sample["qa"]) if qa["category"] in (1, 2)]
            qs = [(qid, qa) for qid, qa in qs if qid in lf.RUN]
            for qi, (qid, qa) in enumerate(qs):
                gold = set()
                for mid in qa.get("evidence", []):
                    gold |= by_msg.get(mid, set())
                if not gold:
                    continue
                run = lf.RUN[qid]
                query = run["query"]["text"]
                bm25 = [h["id"] for h in view.retrieve(view.match_query(query), set(), 100000)]
                dense = [cids[i] for i in np.argsort(-(E @ Q[qi]))]
                fused = lf.rrf(bm25[:500], dense[:500])
                trace = run["backend_stats"]["sag2_trace"]
                q_out.append({
                    "qid": qid, "conv": sid, "split": "dev" if sid == "conv-26" else "test",
                    "category": qa["category"], "type": "temporal" if qa["category"] == 2 else lf.TYPES.get(qid, "aggregation"),
                    "question": query, "answer": str(qa.get("answer", "")), "gold": sorted(gold),
                    "rank": {"bm25": bm25[:TOP], "dense": dense[:TOP], "rrf": fused[:TOP]},
                    "pool": {"rrf100": fused[:100],
                             "sag": list(dict.fromkeys(i for st in trace for i in st.get("candidate_ids", [])))},
                    "jev": [{str(s["id"]): s["score"] for s in st["scores"]} for st in trace if st["stage"] == "jev"],
                    "sag_real_top20": [by_chunk_id[e["chunk_id"]] for e in run["evidence"]],
                    "sag_real_correct": run.get("grade"),
                })
            print(sid, len(cids), "chunks", flush=True)
    write_gz(OUT / "locomo" / "chunks.jsonl.gz", chunks_out)
    write_gz(OUT / "locomo" / "questions.jsonl.gz", q_out)
    print(len(chunks_out), "chunks,", len(q_out), "questions")


def wiki(ds):
    sag2_dir = ROOT / "upstream/SAG-Benchmark/sag2"
    sys.path.insert(0, str(sag2_dir / "scripts"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import sag2
    from benchmark_data import DatasetLoader
    from mh_gate import SAG2_RECORDS, rrf
    loader = DatasetLoader(ds, str(sag2_dir / "dataset"))
    corpus, records = loader.load_corpus(), loader.get_question_records()
    docs = loader.get_docs()
    pos = {d: i for i, d in enumerate(docs)}
    idx_dir = ROOT / "results/indexes/mh"
    digest = hashlib.sha256("\n\x00".join(docs).encode()).hexdigest()[:12]
    E = np.load(idx_dir / f"{ds}_{digest}_docs.f16.npy").astype(np.float32)
    Q = np.load(idx_dir / f"{ds}_{digest}_q.f16.npy").astype(np.float32)
    fp = hashlib.sha256((sag2_dir / "dataset" / f"{ds}_corpus.json").read_bytes()).hexdigest()
    index = sag2.CorpusIndex(idx_dir / f"{ds}_bm25.sqlite", corpus, fp, sag2.DEFAULT_CHUNK_CHARS, index_workers=4)
    db = sqlite3.connect(idx_dir / f"{ds}_bm25.sqlite")
    db.row_factory = sqlite3.Row
    chunks_of = {}
    for row in db.execute("SELECT * FROM chunks ORDER BY id"):
        chunks_of.setdefault(pos[row["full_doc"]], []).append(dict(row))
    sag_by_q = {r["question_index"]: r for r in map(json.loads, open(SAG2_RECORDS[ds]))}
    samples = loader.load_samples()
    out = []
    for qi, rec in enumerate(records):
        sag_row = sag_by_q[qi]
        assert sag_row["question"] == rec["question"]
        gold = sorted(pos[d] for d in rec["gold_docs"] if d in pos)
        expression = index.match_query(rec["question"])
        bm25 = list(dict.fromkeys(pos[h["full_doc"]] for h in index.retrieve(expression, set(), 2000)))
        dense = [int(i) for i in np.argsort(-(E @ Q[qi]))]
        hyb = rrf(bm25[:500], dense[:500])
        order, latest, used = list(hyb[:100]), list(hyb[:100]), set()
        reached = set(order)
        for _ in range(2):  # SAG2 expansion, seeds = first 10 unused passages of the latest round (no judge)
            seeds = [d for d in latest if d not in used][:10]
            used.update(seeds)
            seed_rows = [{**c, "jev_score": 1.0} for d in seeds for c in chunks_of[d]]
            terms = index.expansion_terms(rec["question"], seed_rows, 20) if seed_rows else []
            new = []
            if terms:
                excluded = {c["id"] for d in reached for c in chunks_of[d]}
                hits, _ = index.retrieve_expansion(expression, terms, excluded, 100)
                new = [d for d in dict.fromkeys(pos[h["full_doc"]] for h in hits) if d not in reached]
            reached.update(new)
            order += new
            latest = new
        s = samples[qi]
        out.append({"qid": rec["id"], "question": rec["question"], "gold": gold,
                    "type": s.get("type") or ("%dhop" % len(s["question_decomposition"]) if "question_decomposition" in s else None),
                    "rank": {"bm25": bm25[:TOP], "dense": dense[:TOP], "rrf": hyb[:TOP]},
                    "pool": {"fus_exp": order, "rrf300": hyb[:300]},
                    "sag2_real_top10": [pos.get(d, -1) for d in sag_row["retrieved_docs"]]})
        if (qi + 1) % 200 == 0:
            print(ds, qi + 1, flush=True)
    write_gz(OUT / ds / "docs.jsonl.gz", ({"id": i, "text": d} for i, d in enumerate(docs)))
    write_gz(OUT / ds / "questions.jsonl.gz", out)
    print(ds, len(out), "questions")


if __name__ == "__main__":
    if sys.argv[1] == "locomo":
        locomo()
    else:
        wiki(sys.argv[2])
