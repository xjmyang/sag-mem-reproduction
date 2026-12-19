"""LoCoMo: real SAG-Mem top-20 vs BM25+dense fusion top-20 vs dense top-20 (retrieval only).

Same chunks for every method (SAG-Mem's own chunker: 3 messages, soft 512 BGE tokens) and SAG2's own
SQLite BM25. SAG-Mem rows are the saved real run (results/full/sag-mem/run.jsonl: JEV + expansion,
20 chunks handed to the reader). Dense = text-embedding-3-small on the chunk text the reader sees.
Fusion = RRF (k=60) over BM25 and dense rankings.

Per question (LoCoMo cat 1 multi-hop, cat 2 temporal) and per method we record which gold chunks
(chunks holding an evidence message) are in the 20 chunks, and the BGE token total of those chunks.
Token-matched variants take chunks in rank order until their token total reaches the SAG-Mem
question's total.

Usage: python scripts/locomo_fusion.py [--estimate]
"""
import json
import sys
import tempfile
import threading
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream" / "SAG-Mem-Benchmark"
sys.path.insert(0, str(UP))
sys.path.insert(0, str(ROOT / "scripts"))

from reproduction.experiments.shared.chunk_width import chunk_history  # noqa: E402
from src.backends import sag2_package  # noqa: E402
from src.backends.sag2_adapter import _corpus  # noqa: E402
from src.data.loader import _locomo_history  # noqa: E402
from scale_embed import PRICE_PER_M, env, post  # noqa: E402

K, MSGS, RRF_K = 20, 3, 60
OUT = ROOT / "results" / "locomo_fusion"
IDX = ROOT / "results" / "indexes" / "locomo"
DATA = json.load(open(ROOT / "data/locomo10.json"))
TYPES = {l["qid"]: l["type"] for l in json.load(open(ROOT / "data/questions/multi_hop_types.json"))["labels"]}
RUN = {}
for line in open(ROOT / "results/full/sag-mem/run.jsonl"):
    row = json.loads(line)
    RUN[row["question_id"]] = row


def embed_all(texts, path, usage_path):
    if path.exists():
        return np.load(path).astype(np.float32)
    base, key = env()
    usage, lock, vecs, batch, size = {"tokens": 0, "requests": 0}, threading.Lock(), [], [], 0
    for t in texts:
        if batch and (size + len(t) > 100000 or len(batch) >= 512):
            vecs.append(post(base, key, batch, usage, lock))
            batch, size = [], 0
        batch.append(t)
        size += min(len(t), 24000)
    if batch:
        vecs.append(post(base, key, batch, usage, lock))
    E = np.concatenate(vecs).astype(np.float16)
    np.save(path, E)
    log = json.loads(usage_path.read_text()) if usage_path.exists() else {}
    log[path.name] = {"tokens": usage["tokens"], "requests": usage["requests"],
                      "cost_usd": round(usage["tokens"] / 1e6 * PRICE_PER_M, 6)}
    usage_path.write_text(json.dumps(log, indent=1))
    return E.astype(np.float32)


def rrf(*rankings):
    score = defaultdict(float)
    for r in rankings:
        for i, d in enumerate(r):
            score[d] += 1.0 / (RRF_K + i + 1)
    return sorted(score, key=lambda d: -score[d])


def take_tokens(ranking, tok, budget):
    out, total = [], 0
    for d in ranking:
        if total >= budget:
            break
        out.append(d)
        total += tok[d]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    IDX.mkdir(parents=True, exist_ok=True)
    estimate = "--estimate" in sys.argv
    rows, n_chars = [], 0
    with tempfile.TemporaryDirectory(dir="/dev/shm") as workdir:
        for sample in DATA:
            sid = sample["sample_id"]
            history = _locomo_history(sample, "text")
            corpus, mapping = _corpus(chunk_history(history, MSGS), sag2_package.normalize_chunk)
            view = sag2_package.CorpusIndex(Path(workdir) / f"{sid}.sqlite", corpus, history.digest).query_view()
            cids = sorted(int(c) for c in mapping)
            text = {int(c): m["content"] for c, m in mapping.items()}
            tok = {int(c): int(m["token_count"]) for c, m in mapping.items()}
            by_chunk_id = {m["chunk_id"]: int(c) for c, m in mapping.items()}
            by_msg = defaultdict(set)
            for c, m in mapping.items():
                for s in m["sources"]:
                    by_msg[s["message_id"]].add(int(c))
            qs = [(f"{sid}:{p}", qa) for p, qa in enumerate(sample["qa"]) if qa["category"] in (1, 2)]
            qs = [(qid, qa) for qid, qa in qs if qid in RUN]
            if estimate:
                n_chars += sum(len(text[c]) for c in cids) + sum(len(RUN[q]["query"]["text"]) for q, _ in qs)
                continue
            E = embed_all([text[c] for c in cids], IDX / f"{sid}_{history.digest[:12]}_chunks.f16.npy",
                          OUT / "embedding_usage.json")
            Q = embed_all([RUN[q]["query"]["text"] for q, _ in qs], IDX / f"{sid}_q.f16.npy",
                          OUT / "embedding_usage.json")
            for qi, (qid, qa) in enumerate(qs):
                run = RUN[qid]
                gold = set()
                for mid in qa.get("evidence", []):
                    gold |= by_msg.get(mid, set())
                if not gold:
                    continue
                query = run["query"]["text"]
                bm25 = [h["id"] for h in view.retrieve(view.match_query(query), set(), 100000)]
                dense = [cids[i] for i in np.argsort(-(E @ Q[qi]))]
                fused = rrf(bm25[:500], dense[:500])
                sag = [by_chunk_id[e["chunk_id"]] for e in run["evidence"]]
                sag_pool = sorted({i for st in run["backend_stats"]["sag2_trace"] for i in st.get("candidate_ids", [])})
                sag_tok = sum(tok[c] for c in sag)
                sets = {"sag_real": sag, "bm25_20": bm25[:K], "dense_20": dense[:K], "rrf_20": fused[:K],
                        "dense_tok": take_tokens(dense, tok, sag_tok), "rrf_tok": take_tokens(fused, tok, sag_tok),
                        "sag_pool": sag_pool, "rrf_pool": fused[:len(sag_pool)], "dense_pool": dense[:len(sag_pool)]}
                rows.append({
                    "qid": qid, "type": "temporal" if qa["category"] == 2 else TYPES.get(qid, "aggregation"),
                    "category": qa["category"], "gold": sorted(gold), "chunks": len(cids), "grade": run.get("grade"),
                    "hit": {k: sorted(gold & set(v)) for k, v in sets.items()},
                    "n": {k: len(v) for k, v in sets.items()},
                    "tokens": {k: sum(tok[c] for c in v) for k, v in sets.items()},
                    "gold_rank": {"bm25": [bm25.index(g) + 1 if g in bm25 else None for g in sorted(gold)],
                                  "dense": [dense.index(g) + 1 for g in sorted(gold)],
                                  "rrf": [fused.index(g) + 1 for g in sorted(gold)]},
                })
            print(f"{sid}: {len(cids)} chunks, {len(qs)} questions", flush=True)
    if estimate:
        print(f"~{n_chars / 4 / 1e6:.3f}M tokens, ~${n_chars / 4 / 1e6 * PRICE_PER_M:.4f}")
        return
    (OUT / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
