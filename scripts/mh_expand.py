"""Fusion retrieval + SAG entity expansion on multi-hop QA, free (no LLM): how much evidence can it reach?

Uses SAG2's own index and expansion code (upstream/SAG-Benchmark/sag2/scripts/sag2.py: expansion_terms,
retrieve_expansion) with SAG2's settings: 100 candidates per round, 10 seeds, 20 expansion terms, 2 rounds.
Seeds come from one of two judges:
  oracle  perfect judge: gold passages reached so far (score 1.0) first, padded to 10 with the best-ranked
          non-gold passages (0.1); passages already used as seeds are not reused (SAG2 rule)
  nojudge no LLM at all: the first 10 not-yet-used passages of the latest round, in retrieval order
Variants:
  sag2_oracle     pool = BM25 top-100   (approximates SAG2 with a perfect JEV)
  fus_sag_oracle  pool = RRF(BM25, dense) top-100   (our fusion retrieval + SAG entity expansion)
  fus_sag_nojudge pool = RRF top-100, seeds without any judge
Reported per round r0 (pool), r1, r2: AllEvidence over everything reached and the number of passages reached.
Single-shot baselines with the same perfect judge are in mh_gate.py rows (rrf AE@100) plus rrf/dense AE@200, @300 here.

Usage: python scripts/mh_expand.py musique|2wikimultihopqa [--limit N]
Writes results/mh_gate/<ds>/expand_rows.jsonl.
"""
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAG2 = ROOT / "upstream/SAG-Benchmark/sag2"
sys.path.insert(0, str(SAG2 / "scripts"))
sys.path.insert(0, str(ROOT / "scripts"))

import sag2  # noqa: E402
from benchmark_data import DatasetLoader  # noqa: E402
from mh_gate import rrf  # noqa: E402

CAND_K, SEED_K, TERM_LIMIT, ROUNDS = 100, 10, 20, 2


def main():
    ds = sys.argv[1]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    loader = DatasetLoader(ds, str(SAG2 / "dataset"))
    corpus, records = loader.load_corpus(), loader.get_question_records()
    docs = loader.get_docs()
    pos = {d: i for i, d in enumerate(docs)}
    idx_dir = ROOT / "results/indexes/mh"
    digest = hashlib.sha256("\n\x00".join(docs).encode()).hexdigest()[:12]
    E = np.load(idx_dir / f"{ds}_{digest}_docs.f16.npy").astype(np.float32)
    Q = np.load(idx_dir / f"{ds}_{digest}_q.f16.npy").astype(np.float32)
    fp = hashlib.sha256((SAG2 / "dataset" / f"{ds}_corpus.json").read_bytes()).hexdigest()
    index = sag2.CorpusIndex(idx_dir / f"{ds}_bm25.sqlite", corpus, fp, sag2.DEFAULT_CHUNK_CHARS, index_workers=4)

    db = sqlite3.connect(idx_dir / f"{ds}_bm25.sqlite")
    db.row_factory = sqlite3.Row
    chunks_of = {}
    for row in db.execute("SELECT * FROM chunks ORDER BY id"):
        chunks_of.setdefault(pos[row["full_doc"]], []).append(dict(row))

    def expand(query, expression, pool, gold, judge):
        reached, order = set(pool), list(pool)
        rounds = [list(pool)]
        used = set()
        latest = list(pool)
        out = [{"ae": float(gold <= reached), "n": len(reached)}]
        for _ in range(ROUNDS):
            if judge == "oracle":
                good = [d for d in order if d in gold and d not in used]
                pad = [d for d in latest + order if d not in gold and d not in used]
                seeds = list(dict.fromkeys(good + pad))[:SEED_K]
                score = {d: 1.0 if d in gold else 0.1 for d in seeds}
            else:
                seeds = [d for d in latest if d not in used][:SEED_K]
                score = {d: 1.0 for d in seeds}
            used.update(seeds)
            seed_rows = [{**c, "jev_score": score[d]} for d in seeds for c in chunks_of[d]]
            terms = index.expansion_terms(query, seed_rows, TERM_LIMIT) if seed_rows else []
            new = []
            if terms:
                excluded = {c["id"] for d in reached for c in chunks_of[d]}
                hits, _ = index.retrieve_expansion(expression, terms, excluded, CAND_K)
                new = [d for d in dict.fromkeys(pos[h["full_doc"]] for h in hits) if d not in reached]
            reached.update(new)
            order += new
            latest = new
            rounds.append(new)
            out.append({"ae": float(gold <= reached), "n": len(reached), "terms": [t["term"] for t in terms][:20]})
        return out

    gate = {json.loads(l)["qi"]: json.loads(l) for l in open(ROOT / "results/mh_gate" / ds / "rows.jsonl")}
    out_path = ROOT / "results/mh_gate" / ds / "expand_rows.jsonl"
    t0 = time.time()
    with open(out_path, "w") as out:
        for qi, rec in enumerate(records[:limit]):
            gold = {pos[d] for d in rec["gold_docs"]}
            expression = index.match_query(rec["question"])
            hits = index.retrieve(expression, set(), 2000)
            bm25 = list(dict.fromkeys(pos[h["full_doc"]] for h in hits))
            dense = [int(i) for i in np.argsort(-(E @ Q[qi]))]
            hyb = rrf(bm25[:500], dense[:500])
            res = {
                "sag2_oracle": expand(rec["question"], expression, bm25[:CAND_K], gold, "oracle"),
                "fus_sag_oracle": expand(rec["question"], expression, hyb[:CAND_K], gold, "oracle"),
                "fus_sag_nojudge": expand(rec["question"], expression, hyb[:CAND_K], gold, "nojudge"),
            }
            base = {f"{name}@{k}": float(gold <= set(r[:k])) for name, r in (("rrf", hyb), ("dense", dense))
                    for k in (100, 200, 300)}
            g = gate[qi]
            row = {"qi": qi, "type": g["type"], "variants": res, "base": base,
                   "sag2_real_ae10": g["m"]["sag2"]["AE@10"]}
            out.write(json.dumps(row) + "\n")
            if (qi + 1) % 100 == 0:
                print(f"{ds}: {qi+1} questions, {time.time()-t0:.0f}s", flush=True)
    print(f"{ds}: done, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
