"""Report for scripts/locomo_select.py, paired with locomo_fusion baselines on the same questions.

Usage: python scripts/locomo_select_report.py [model ...]   (default gpt-4o-mini)
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
models = sys.argv[1:] or ["gpt-4o-mini"]
base = {r["qid"]: r for r in map(json.loads, open(ROOT / "results/locomo_fusion/rows.jsonl"))}


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


ae = defaultdict(dict)   # method -> qid -> bool (all evidence at 20)
ae10 = defaultdict(dict)
rec = defaultdict(dict)
tok = defaultdict(dict)
cat = {}
for m in models:
    for r in map(json.loads, open(ROOT / "results/locomo_select" / m / "rows.jsonl")):
        g = set(r["gold"])
        name = f"{m}@{r['pool']}"
        ae[name][r["qid"]] = g <= set(r["ranked"][:20])
        ae10[name][r["qid"]] = g <= set(r["ranked"][:10])
        rec[name][r["qid"]] = len(g & set(r["ranked"][:20])) / len(g)
        tok[name][r["qid"]] = r["tokens20"]
        ae[f"pool:{r['pool']}"][r["qid"]] = g <= set(r["ranked"])
        cat[r["qid"]] = r["category"]
qids = sorted(set.intersection(*(set(v) for k, v in ae.items() if "@" in k)))
for q in qids:
    b = base[q]
    for k in ("sag_real", "dense_20", "rrf_20", "bm25_20"):
        ae[k][q] = len(b["hit"][k]) == len(b["gold"])
        rec[k][q] = len(b["hit"][k]) / len(b["gold"])
        tok[k][q] = b["tokens"][k]

groups = {"all": qids, "multi_hop": [q for q in qids if cat[q] == 1], "temporal": [q for q in qids if cat[q] == 2]}
order = ["sag_real"] + [k for k in ae if "@" in k] + ["dense_20", "rrf_20", "bm25_20"] + [k for k in ae if k.startswith("pool:")]
for g, qs in groups.items():
    print(f"\n== {g} (n={len(qs)})")
    print(f"  {'method':22s} {'AE@20':>6s} {'AE@10':>6s} {'rec@20':>7s} {'tok20':>6s}  vs sag_real (sag-only/other-only p)")
    for k in order:
        a = 100 * sum(ae[k][q] for q in qs) / len(qs)
        a10 = f"{100 * sum(ae10[k][q] for q in qs) / len(qs):6.1f}" if k in ae10 else "     -"
        r = f"{100 * sum(rec[k][q] for q in qs) / len(qs):7.1f}" if k in rec else "      -"
        t = f"{sum(tok[k][q] for q in qs) / len(qs):6.0f}" if k in tok else "     -"
        b = sum(ae["sag_real"][q] and not ae[k][q] for q in qs)
        c = sum(ae[k][q] and not ae["sag_real"][q] for q in qs)
        print(f"  {k:22s} {a:6.1f} {a10} {r} {t}  {b}/{c} p={mcnemar(b, c):.3g}")
