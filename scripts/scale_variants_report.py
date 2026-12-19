"""Summarise scale_variants.py: per question type, share of questions whose evidence is ALL reached.

Usage: python scripts/scale_variants_report.py [--dir scale_variants_v2] lme_m [lme_s]
For each type and variant: all = every gold chunk reached; rec = gold-chunk recall; sess = every gold session hit.
Paired McNemar (all) of each variant against 'sag'. Writes results/scale_variants/<ds>/summary.json.
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["sag", "hyb_sag", "hyb_dense", "hyb_mix", "hyb_mix_div", "bm25_100", "dense_100", "rrf_100",
         "bm25_20", "dense_20", "rrf_20"]
SELECTED = [f"{v}>{sel}" for sel in ("dense20", "rrf20")
            for v in ("sag", "hyb_sag", "hyb_dense", "hyb_mix", "bm25_100", "dense_100", "rrf_100")]
SRC = sys.argv[sys.argv.index("--dir") + 1] if "--dir" in sys.argv else "scale_variants"
TYPES = ["ALL", "multi-session", "temporal-reasoning", "knowledge-update", "single-session-preference",
         "single-session-user", "single-session-assistant"]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(ds):
    rows = {}
    for path in sorted((ROOT / "results" / SRC / ds).glob("rows_*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            rows[r["qid"]] = r
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows.values():
        groups["ALL"].append(r)
        groups[r["type"]].append(r)
    out = {}
    for typ in TYPES:
        g = groups.get(typ)
        if not g:
            continue
        gold = sum(r["gold_chunks"] for r in g)
        out[typ] = {"n": len(g)}
        for v in ORDER + [v for v in SELECTED if v in g[0]["v"]]:
            alls = sum(r["v"][v]["all"] for r in g)
            b = sum(r["v"]["sag"]["all"] and not r["v"][v]["all"] for r in g)
            c = sum(r["v"][v]["all"] and not r["v"]["sag"]["all"] for r in g)
            out[typ][v] = {"all": round(alls / len(g), 3), "rec": round(sum(r["v"][v]["hit"] for r in g) / gold, 3),
                           "sess": round(sum(r["v"][v]["sess_all"] for r in g) / len(g), 3),
                           "vs_sag_lost": b, "vs_sag_gained": c, "p": mcnemar(b, c)}
    return out


def main():
    for ds in [a for a in sys.argv[1:] if a.startswith(("lme_", "halu_"))]:
        rows = load(ds)
        s = summarize(rows)
        (ROOT / "results" / SRC / ds / "summary.json").write_text(json.dumps(s, indent=1))
        print(f"== {ds}: {len(rows)} questions  (all-evidence share / chunk recall / all-sessions share; vs sag lost/gained p)")
        for typ, d in s.items():
            print(f"-- {typ} (n={d['n']})")
            for v in [v for v in ORDER + SELECTED if v in d]:
                x = d[v]
                print(f"   {v:20s} all {x['all']:.3f}  rec {x['rec']:.3f}  sess {x['sess']:.3f}   "
                      f"{x['vs_sag_lost']}/{x['vs_sag_gained']} p={x['p']:.2g}")


if __name__ == "__main__":
    main()
