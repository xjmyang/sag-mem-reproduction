"""Summarise scale stage 0: small vs large history, paired on identical questions.

Usage: python scripts/scale_report.py lme_s lme_m   |   python scripts/scale_report.py halu_medium halu_long
Prints per question type, for the questions present in BOTH runs:
  chunks     mean indexed chunks per history
  ch0 / chO  gold-chunk recall in round-0 pool / after an oracle-seeded expansion round (turn-level gold)
  all0/allO  share of questions with ALL gold chunks reached
  ss0 / ssO  gold-session hit rate (session counted if any of its chunks is reached)
  sall0/sallO share of questions with ALL gold sessions hit
  >20        share of questions with more than 20 gold chunks (cannot all fit SAG's top-20)
plus McNemar exact p for all-gold-sessions-hit (round 0 and oracle), small vs large.
Writes results/scale_stage0/summary_<small>_<large>.json.
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return {r["qid"]: r for r in map(json.loads, open(ROOT / "results/scale_stage0" / name / "rows.jsonl"))}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def stats(rows):
    g = sum(r["gold_chunks"] for r in rows)
    s = sum(r["gold_sessions"] for r in rows)
    n = len(rows)
    f = lambda num, den: round(num / den, 3) if den else None  # noqa: E731
    return {
        "n": n, "chunks": round(sum(r["corpus_chunks"] for r in rows) / n),
        "ch0": f(sum(r["hop0"] for r in rows), g), "chO": f(sum(r["hop1_oracle"] for r in rows), g),
        "all0": f(sum(r["gold_chunks"] > 0 and r["hop0"] == r["gold_chunks"] for r in rows),
                  sum(r["gold_chunks"] > 0 for r in rows)),
        "allO": f(sum(r["gold_chunks"] > 0 and r["hop1_oracle"] == r["gold_chunks"] for r in rows),
                  sum(r["gold_chunks"] > 0 for r in rows)),
        "ss0": f(sum(r["sess_hop0"] for r in rows), s), "ssO": f(sum(r["sess_hop1_oracle"] for r in rows), s),
        "sall0": f(sum(r["sess_hop0"] == r["gold_sessions"] for r in rows), n),
        "sallO": f(sum(r["sess_hop1_oracle"] == r["gold_sessions"] for r in rows), n),
        ">20": f(sum(r["gold_chunks"] > 20 for r in rows), n),
        "gold_sess_mean": round(s / n, 2),
    }


def main():
    small_name, large_name = sys.argv[1], sys.argv[2]
    small, large = load(small_name), load(large_name)
    common = sorted(set(small) & set(large))
    by_type = defaultdict(list)
    for q in common:
        by_type[small[q]["type"]].append(q)
        by_type["ALL"].append(q)
    out = {}
    cols = ["n", "chunks", "ch0", "chO", "all0", "allO", "ss0", "ssO", "sall0", "sallO", ">20", "gold_sess_mean"]
    print(f"{small_name} vs {large_name}: {len(common)} paired questions")
    print(f"{'type':32s} {'run':12s} " + " ".join(f"{c:>6s}" for c in cols))
    for typ in sorted(by_type, key=lambda t: (t != "ALL", t)):
        qs = by_type[typ]
        out[typ] = {}
        for name, data in ((small_name, small), (large_name, large)):
            s = stats([data[q] for q in qs])
            out[typ][name] = s
            print(f"{typ[:32]:32s} {name:12s} " + " ".join(f"{str(s[c]):>6s}" for c in cols))
        for key, field in (("p_sall0", "sess_hop0"), ("p_sallO", "sess_hop1_oracle")):
            hit = lambda r: r[field] == r["gold_sessions"]  # noqa: E731
            b = sum(hit(small[q]) and not hit(large[q]) for q in qs)
            c = sum(hit(large[q]) and not hit(small[q]) for q in qs)
            out[typ][key] = {"lost": b, "gained": c, "p": mcnemar(b, c)}
        print(f"{'':32s} {'paired':12s} all-sessions lost/gained round0 {out[typ]['p_sall0']['lost']}/"
              f"{out[typ]['p_sall0']['gained']} p={out[typ]['p_sall0']['p']:.2g} | oracle "
              f"{out[typ]['p_sallO']['lost']}/{out[typ]['p_sallO']['gained']} p={out[typ]['p_sallO']['p']:.2g}")
    (ROOT / "results/scale_stage0" / f"summary_{small_name}_{large_name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
