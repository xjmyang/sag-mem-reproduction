"""Summarise scripts/mh_expand.py rows.

Usage: python scripts/mh_expand_report.py 2wikimultihopqa [musique]
For each question group: AllEvidence reach after the pool (r0), one and two expansion rounds (r1, r2) with the
mean number of passages reached, budget-matched single-shot baselines (rrf/dense top-100/200/300 with a perfect
judge), real SAG2 AllEvidence@10, and paired McNemar of each expansion variant (r2) against rrf@300.
Writes results/mh_gate/<ds>/expand_summary.json.
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ["sag2_oracle", "fus_sag_oracle", "fus_sag_nojudge"]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def summarize(rows):
    n = len(rows)
    s = {"n": n}
    for v in VARIANTS:
        s[v] = [{"ae": round(sum(r["variants"][v][k]["ae"] for r in rows) / n, 4),
                 "reached": round(sum(r["variants"][v][k]["n"] for r in rows) / n, 1)} for k in range(3)]
        b = sum(r["variants"][v][2]["ae"] > r["base"]["rrf@300"] for r in rows)
        c = sum(r["base"]["rrf@300"] > r["variants"][v][2]["ae"] for r in rows)
        s[v + "_vs_rrf300"] = {"variant_only": b, "rrf300_only": c, "p": mcnemar(b, c)}
    for k in rows[0]["base"]:
        s[k] = round(sum(r["base"][k] for r in rows) / n, 4)
    s["sag2_real_ae10"] = round(sum(r["sag2_real_ae10"] for r in rows) / n, 4)
    return s


def main():
    for ds in sys.argv[1:]:
        rows = [json.loads(l) for l in open(ROOT / "results/mh_gate" / ds / "expand_rows.jsonl")]
        groups = defaultdict(list)
        for r in rows:
            groups["ALL"].append(r)
            groups[r["type"]].append(r)
        summary = {g: summarize(v) for g, v in groups.items()}
        (ROOT / "results/mh_gate" / ds / "expand_summary.json").write_text(json.dumps(summary, indent=1))
        print(f"== {ds}: {len(rows)} questions (AllEvidence reach %, mean passages reached)")
        for g in ["ALL"] + sorted(k for k in groups if k != "ALL"):
            s = summary[g]
            print(f"-- {g} (n={s['n']})   SAG2 real AE@10 {s['sag2_real_ae10']*100:.1f}   "
                  + "  ".join(f"{k} {s[k]*100:.1f}" for k in ("rrf@100", "rrf@200", "rrf@300", "dense@300")))
            for v in VARIANTS:
                rr = s[v]
                print(f"   {v:16s} " + "  ".join(f"r{k} {rr[k]['ae']*100:5.1f} ({rr[k]['reached']:.0f})" for k in range(3))
                      + f"   vs rrf@300: {s[v + '_vs_rrf300']}")


if __name__ == "__main__":
    main()
