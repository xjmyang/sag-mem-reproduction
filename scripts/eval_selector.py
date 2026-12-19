"""Evaluate an evidence selector on the exported fixed-pool data (results/selector_data/<name>/).

Predictions: JSONL, one line per question: {"qid": "...", "ranked": [id, id, ...]}
(ids = chunk ids for LoCoMo, passage ids for wiki; best first; only the first K are used).

  python scripts/eval_selector.py results/selector_data/locomo preds.jsonl [--k 20] [--split test]
  python scripts/eval_selector.py results/selector_data/musique preds.jsonl [--k 10]

Reports AllEvidence@K (all gold ids in the first K), Recall@K, tokens of the K chunks (LoCoMo, BGE tokens),
and paired McNemar tests against the real JEV-based system (SAG-Mem top-20 / SAG2 top-10) and RRF top-K.
"""
import argparse
import gzip
import json
from collections import defaultdict
from math import comb
from pathlib import Path


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("pred", nargs="?")
    ap.add_argument("--k", type=int)
    ap.add_argument("--split", default=None, help="LoCoMo: dev (conv-26) or test (other 9 conversations)")
    args = ap.parse_args()
    data = Path(args.data)
    qs = [json.loads(l) for l in gzip.open(data / "questions.jsonl.gz", "rt")]
    locomo = "sag_real_top20" in qs[0]
    k = args.k or (20 if locomo else 10)
    if args.split:
        qs = [q for q in qs if q.get("split") == args.split]
    tokens = {}
    if locomo:
        for c in map(json.loads, gzip.open(data / "chunks.jsonl.gz", "rt")):
            tokens[(c["conv"], c["id"])] = c["tokens_bge"]
    preds = {}
    if args.pred:
        preds = {r["qid"]: r["ranked"] for r in map(json.loads, open(args.pred))}
    real = "sag_real_top20" if locomo else "sag2_real_top10"
    pool_name = "rrf100" if locomo else "fus_exp"
    methods = {"real_jev_system": lambda q: q[real], f"rrf_{k}": lambda q: q["rank"]["rrf"][:k],
               f"dense_{k}": lambda q: q["rank"]["dense"][:k], f"bm25_{k}": lambda q: q["rank"]["bm25"][:k],
               f"pool:{pool_name}(upper bound)": lambda q: q["pool"][pool_name]}
    if preds:
        missing = [q["qid"] for q in qs if q["qid"] not in preds]
        if missing:
            print(f"warning: {len(missing)} questions have no prediction (counted as empty)")
        outside = sum(len(set(preds.get(q["qid"], [])[:k]) - set(q["pool"][pool_name])) for q in qs)
        print(f"selected ids outside pool {pool_name}: {outside}")
        methods = {"selector": lambda q: preds.get(q["qid"], [])[:k], **methods}

    groups = defaultdict(list)
    for q in qs:
        groups["all"].append(q)
        groups["type:" + str(q.get("type"))].append(q)
        if locomo:
            groups["multi_hop" if q["category"] == 1 else "temporal"].append(q)
    hit = {m: {q["qid"]: set(q["gold"]) <= set(f(q)) for q in qs} for m, f in methods.items()}
    for g in sorted(groups, key=lambda g: (g != "all", g)):
        rs = groups[g]
        if len(rs) < 10 and g != "all":
            continue
        print(f"\n== {g} (n={len(rs)})")
        for m, f in methods.items():
            ae = 100 * sum(hit[m][q["qid"]] for q in rs) / len(rs)
            rec = 100 * sum(len(set(q["gold"]) & set(f(q))) / len(q["gold"]) for q in rs) / len(rs)
            line = f"  {m:28s} AE@{k} {ae:5.1f}  recall {rec:5.1f}"
            if locomo:
                line += f"  tokens {sum(sum(tokens[(q['conv'], c)] for c in f(q)) for q in rs) / len(rs):6.0f}"
            if m in ("selector",) or (not preds and m.startswith("rrf")):
                for ref in ("real_jev_system", f"rrf_{k}"):
                    if ref == m:
                        continue
                    b = sum(hit[m][q["qid"]] and not hit[ref][q["qid"]] for q in rs)
                    c = sum(hit[ref][q["qid"]] and not hit[m][q["qid"]] for q in rs)
                    line += f" | vs {ref}: {b}/{c} p={mcnemar(b, c):.2g}"
            print(line)


if __name__ == "__main__":
    main()
