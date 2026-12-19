"""Summarise scripts/mh_gate.py rows.

Usage: python scripts/mh_gate_report.py musique [2wikimultihopqa]
Prints, per question group: Recall@5/@10 and AllEvidence@10/@20/@100 for bm25, dense, rrf, the oracle
dense-expansion reach (100 candidates) and SAG2 (real JEV, top-10); paired McNemar on AllEvidence@10
between SAG2 and the single-shot retrievers; and (MuSiQue) where each hop's passage ranks.
Writes results/mh_gate/<ds>/summary.json.
"""
import json
import statistics as st
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["bm25", "dense", "rrf", "hyb_dense_oracle", "sag2"]
SHOW = ["R@5", "R@10", "AE@10", "AE@20", "AE@100"]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def summarize(rows):
    out = {"n": len(rows)}
    for m in METHODS:
        if rows[0]["m"].get(m) is None:
            continue
        out[m] = {k: round(sum(r["m"][m][k] for r in rows) / len(rows), 4) for k in rows[0]["m"][m]}
    paired = {}
    for m in ["dense", "rrf"]:
        for k in ["AE@10", "AE@100"]:
            b = sum(r["m"]["sag2"]["AE@10"] > r["m"][m][k] for r in rows)
            c = sum(r["m"][m][k] > r["m"]["sag2"]["AE@10"] for r in rows)
            paired[f"sag2@10 vs {m} {k}"] = {"sag2_only": b, f"{m}_only": c, "p": mcnemar(b, c)}
    out["paired"] = paired
    return out


def hop_table(rows):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for j, h in enumerate(r["hop_ranks"]):
            pos = "first" if j == 0 else ("last" if j == len(r["hop_ranks"]) - 1 else "middle")
            for m in ("bm25", "dense"):
                by[(r["hops"], pos)][m].append(h[m] if h[m] is not None else 10 ** 6)
    table = {}
    for (hops, pos), d in sorted(by.items()):
        table[f"{hops}hop/{pos}"] = {
            m: {"n": len(v), "median_rank": st.median(v),
                "in_top10": round(sum(x <= 10 for x in v) / len(v), 3),
                "in_top100": round(sum(x <= 100 for x in v) / len(v), 3)} for m, v in d.items()}
    return table


def main():
    for ds in sys.argv[1:]:
        rows = [json.loads(l) for l in open(ROOT / "results/mh_gate" / ds / "rows.jsonl")]
        groups = defaultdict(list)
        for r in rows:
            groups["ALL"].append(r)
            groups[r["type"]].append(r)
        summary = {g: summarize(v) for g, v in groups.items()}
        if ds == "musique":
            summary["hop_position"] = hop_table(rows)
        summary["missing_gold_passages"] = sum(r["missing_gold"] for r in rows)
        (ROOT / "results/mh_gate" / ds / "summary.json").write_text(json.dumps(summary, indent=1))
        print(f"== {ds}: {len(rows)} questions; gold passages not found verbatim in corpus: "
              f"{summary['missing_gold_passages']}")
        for g in ["ALL"] + sorted(k for k in groups if k != "ALL"):
            s = summary[g]
            print(f"-- {g} (n={s['n']})")
            for m in METHODS:
                if m in s:
                    print(f"   {m:17s} " + "  ".join(f"{k} {s[m][k]*100:5.1f}" for k in SHOW))
            for name, v in s["paired"].items():
                print(f"   {name:24s} {v}")
        if ds == "musique":
            print("-- where each hop's gold passage ranks (MuSiQue decomposition order)")
            for key, d in summary["hop_position"].items():
                print(f"   {key:14s} " + "  ".join(
                    f"{m}: med {v['median_rank']:>7} top10 {v['in_top10']*100:5.1f}% top100 {v['in_top100']*100:5.1f}%"
                    for m, v in d.items()))


if __name__ == "__main__":
    main()
