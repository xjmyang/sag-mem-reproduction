"""Free gate on multi-hop QA: does dense / BM25+dense fusion retrieval already reach the evidence SAG2 reaches?

Data: HippoRAG 2 pinned subsets used by SAG2 (1,000 questions each; MuSiQue 11,656 passages, 2Wiki 6,119),
in upstream/SAG-Benchmark/sag2/dataset/. Evaluation unit = source passage ("title\\ntext"), exactly as SAG2.

Rankings per question (no LLM):
  bm25   SAG2's own BM25 index (sag2.CorpusIndex), chunks folded to passages in rank order
  dense  text-embedding-3-small cosine over passages
  rrf    RRF(bm25[:500], dense[:500]), k=60
  hyb_dense_oracle  rrf top-50 + 50 passages from seed-conditioned dense expansion (probe = normalize(q + seed)),
                    seeds = gold passages in the rrf top-50, padded to 10 with the best non-gold (perfect judge),
                    i.e. the LongMemEval "improved SAG" reach with an oracle judge, 100 candidates
Metrics: Recall@k, AllEvidence@k for k in 1,2,5,10,20,50,100; rank of each gold passage by hop position (MuSiQue).
SAG2's own per-question records (top-10, real JEV) are joined for paired comparison.

Usage: python scripts/mh_gate.py musique|2wikimultihopqa [--estimate]
Writes results/mh_gate/<ds>/rows.jsonl and embeddings under results/indexes/mh/.
"""
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAG2 = ROOT / "upstream/SAG-Benchmark/sag2"
sys.path.insert(0, str(SAG2 / "scripts"))
sys.path.insert(0, str(ROOT / "scripts"))

import sag2  # noqa: E402
from benchmark_data import DatasetLoader  # noqa: E402
from scale_embed import PRICE_PER_M, clip, env, post  # noqa: E402

KS = (1, 2, 5, 10, 20, 50, 100)
RRF_K, POOL, EXP, SEEDS = 60, 50, 50, 10
SAG2_RECORDS = {"musique": SAG2 / "results/controls/sag2_h2/questions.jsonl",
                "2wikimultihopqa": SAG2 / "results/benchmarks/2wikimultihopqa/questions.jsonl"}


def rrf(*rankings, k=RRF_K):
    score = {}
    for ranking in rankings:
        for i, d in enumerate(ranking):
            score[d] = score.get(d, 0.0) + 1.0 / (k + i + 1)
    return sorted(score, key=lambda d: (-score[d], d))


def metrics(gold, ranking):
    out = {}
    for k in KS:
        top = set(ranking[:k])
        out[f"R@{k}"] = len(gold & top) / len(gold)
        out[f"AE@{k}"] = float(gold <= top)
    return out


def embed_all(texts, path, usage_path):
    """Embed texts once (resumable by file); returns L2-normalised float32 matrix."""
    if path.exists():
        return np.load(path).astype(np.float32)
    base, key = env()
    usage, lock, vecs = {"tokens": 0, "requests": 0}, threading.Lock(), []
    batch, size = [], 0
    for t in texts + [None]:
        if t is None or (batch and (size + len(t) > 100000 or len(batch) >= 512)):
            vecs.append(post(base, key, batch, usage, lock))
            batch, size = [], 0
            if t is None:
                break
        batch.append(t)
        size += min(len(t), 24000)
    E = np.concatenate(vecs).astype(np.float16)
    np.save(path, E)
    log = json.loads(usage_path.read_text()) if usage_path.exists() else {}
    log[path.name] = {"tokens": usage["tokens"], "requests": usage["requests"],
                      "cost_usd": round(usage["tokens"] / 1e6 * PRICE_PER_M, 5)}
    usage_path.write_text(json.dumps(log, indent=1))
    return E.astype(np.float32)


def main():
    ds = sys.argv[1]
    loader = DatasetLoader(ds, str(SAG2 / "dataset"))
    corpus, records, samples = loader.load_corpus(), loader.get_question_records(), loader.load_samples()
    docs = loader.get_docs()
    pos = {d: i for i, d in enumerate(docs)}
    if "--estimate" in sys.argv:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        n = sum(len(enc.encode(clip(t), disallowed_special=())) for t in docs + [r["question"] for r in records])
        print(f"{ds}: {len(docs)} passages, {len(records)} questions, {n/1e6:.2f}M tokens, ${n/1e6*PRICE_PER_M:.3f}")
        return

    idx_dir = ROOT / "results/indexes/mh"
    idx_dir.mkdir(parents=True, exist_ok=True)
    usage_path = ROOT / "results/mh_gate/embedding_usage.json"
    usage_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256("\n\x00".join(docs).encode()).hexdigest()[:12]
    E = embed_all([clip(d) for d in docs], idx_dir / f"{ds}_{digest}_docs.f16.npy", usage_path)
    Q = embed_all([r["question"] for r in records], idx_dir / f"{ds}_{digest}_q.f16.npy", usage_path)

    fp = hashlib.sha256((SAG2 / "dataset" / f"{ds}_corpus.json").read_bytes()).hexdigest()
    index = sag2.CorpusIndex(idx_dir / f"{ds}_bm25.sqlite", corpus, fp, sag2.DEFAULT_CHUNK_CHARS, index_workers=4)

    sag_rows = [json.loads(l) for l in open(SAG2_RECORDS[ds])]
    sag_by_q = {r["question_index"]: r for r in sag_rows}

    out_dir = ROOT / "results/mh_gate" / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out_dir / "rows.jsonl", "w") as out:
        for qi, (rec, sample) in enumerate(zip(records, samples, strict=True)):
            gold = {pos[d] for d in rec["gold_docs"] if d in pos}
            missing_gold = len(rec["gold_docs"]) - len(gold)
            hits = index.retrieve(index.match_query(rec["question"]), set(), 2000)
            bm25 = list(dict.fromkeys(pos[h["full_doc"]] for h in hits if h["full_doc"] in pos))
            qv = Q[qi]
            sims = E @ qv
            dense = [int(i) for i in np.argsort(-sims)]
            hyb = rrf(bm25[:500], dense[:500])
            gold_full = set(gold) | {-1 - j for j in range(missing_gold)}  # unmatched gold counts as a miss

            # oracle-seeded dense expansion (LongMemEval "improved SAG" reach)
            pool = hyb[:POOL]
            seeds = ([d for d in pool if d in gold] + [d for d in pool if d not in gold])[:SEEDS]
            lists = []
            for s in seeds:
                probe = qv + E[s]
                probe /= np.linalg.norm(probe)
                lists.append([int(i) for i in np.argsort(-(E @ probe))[: EXP + POOL + 5]])
            exp, seen = [], set(pool)
            for rank in range(max(map(len, lists))):
                for lst in lists:
                    if rank < len(lst) and lst[rank] not in seen and len(exp) < EXP:
                        seen.add(lst[rank])
                        exp.append(lst[rank])
            reach = pool + exp

            # hop position of each gold passage (MuSiQue decomposition order)
            hop_ranks = []
            if ds == "musique":
                for step in sample["question_decomposition"]:
                    p = sample["paragraphs"][step["paragraph_support_idx"]]
                    d = pos.get(f"{p['title']}\n{p.get('paragraph_text') or p.get('text') or ''}")
                    hop_ranks.append({"bm25": bm25.index(d) + 1 if d in bm25 else None,
                                      "dense": dense.index(d) + 1 if d is not None else None})
                hops = len(sample["question_decomposition"])
                qtype = f"{hops}hop"
            else:
                hops, qtype = None, sample["type"]

            sag = sag_by_q.get(qi)
            sag_ranking = []
            if sag is not None:
                assert sag.get("dataset_sample_id", sag.get("id")) == rec["id"], (qi, rec["id"])
                sag_ranking = [pos.get(d, -10**6 - j) for j, d in enumerate(sag["retrieved_docs"])]
            row = {"qi": qi, "id": rec["id"], "type": qtype, "hops": hops, "n_gold": len(rec["gold_docs"]),
                   "missing_gold": missing_gold,
                   "m": {"bm25": metrics(gold_full, bm25), "dense": metrics(gold_full, dense),
                         "rrf": metrics(gold_full, hyb), "hyb_dense_oracle": metrics(gold_full, reach),
                         "sag2": metrics(gold_full, sag_ranking) if sag is not None else None},
                   "gold_rank": {"bm25": sorted(bm25.index(d) + 1 if d in bm25 else 10**6 for d in gold),
                                 "dense": sorted(dense.index(d) + 1 for d in gold),
                                 "rrf": sorted(hyb.index(d) + 1 if d in hyb else 10**6 for d in gold)},
                   "hop_ranks": hop_ranks}
            out.write(json.dumps(row) + "\n")
            if (qi + 1) % 200 == 0:
                print(f"{ds}: {qi+1} questions, {time.time()-t0:.0f}s", flush=True)
    print(f"{ds}: done, {len(records)} questions", flush=True)


if __name__ == "__main__":
    main()
