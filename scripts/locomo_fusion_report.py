"""Report for scripts/locomo_fusion.py: all-evidence rate, gold-chunk recall, tokens, McNemar vs SAG-Mem."""
import json
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "locomo_fusion"
rows = [json.loads(l) for l in open(OUT / "rows.jsonl")]
SETS = ["sag_real", "bm25_20", "dense_20", "rrf_20", "dense_tok", "rrf_tok", "sag_pool", "dense_pool", "rrf_pool"]
VS = ["dense_20", "rrf_20", "dense_tok", "rrf_tok"]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def ae(r, s):
    return len(r["hit"][s]) == len(r["gold"])


groups = defaultdict(list)
for r in rows:
    groups["all"].append(r)
    groups["temporal" if r["category"] == 2 else "multi_hop"].append(r)
    if r["category"] == 1:
        groups["mh:" + r["type"]].append(r)

summary = {}
for g, rs in groups.items():
    gold_n = sum(len(r["gold"]) for r in rs)
    s = {"questions": len(rs), "gold_chunks_mean": round(gold_n / len(rs), 2)}
    for k in SETS:
        s[k] = {"all_evidence": round(100 * sum(ae(r, k) for r in rs) / len(rs), 1),
                "chunk_recall": round(100 * sum(len(r["hit"][k]) for r in rs) / gold_n, 1),
                "n_mean": round(sum(r["n"][k] for r in rs) / len(rs), 1),
                "tokens_mean": round(sum(r["tokens"][k] for r in rs) / len(rs))}
    s["mcnemar_all_evidence"] = {}
    for k in VS:
        b = sum(ae(r, "sag_real") and not ae(r, k) for r in rs)
        c = sum(ae(r, k) and not ae(r, "sag_real") for r in rs)
        s["mcnemar_all_evidence"][k] = {"sag_only": b, "other_only": c, "p": mcnemar(b, c)}
    summary[g] = s

(OUT / "summary.json").write_text(json.dumps(summary, indent=1))
order = ["all", "multi_hop", "temporal"] + sorted(g for g in groups if g.startswith("mh:"))
for g in order:
    s = summary[g]
    print(f"\n== {g}  (n={s['questions']}, gold chunks/q {s['gold_chunks_mean']})")
    print(f"  {'set':11s} {'AE%':>6s} {'recall%':>8s} {'n':>6s} {'tokens':>7s}")
    for k in SETS:
        v = s[k]
        print(f"  {k:11s} {v['all_evidence']:6.1f} {v['chunk_recall']:8.1f} {v['n_mean']:6.1f} {v['tokens_mean']:7d}")
    print("  McNemar AE, SAG-only / other-only / p: " + "; ".join(
        f"{k} {m['sag_only']}/{m['other_only']} p={m['p']:.3g}" for k, m in s["mcnemar_all_evidence"].items()))
