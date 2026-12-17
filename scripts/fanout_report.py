"""Summarise results/fanout_stage0/rows.jsonl (E1 bridge fan-out, free stage). Writes results/fanout_stage0/summary.json.

Subsets of chain questions:
  all          46 items
  needs_exp    hop 2 NOT in the first-round pool at k=0 (only expansion can bring it back)
  overlap / no_overlap   hop-2 message shares a content stem with the chain question (it can outrank same-name
               chunks under SAG's expansion ranking expression) or not
Usage: python scripts/fanout_report.py [n9]
"""
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / ("fanout_stage0" if len(__import__("sys").argv) < 2 else f"fanout_stage0_{__import__('sys').argv[1]}")


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def pct(x, n):
    return round(100 * x / n, 1) if n else None


def main():
    rows = [json.loads(l) for l in open(OUT / "rows.jsonl")]
    base = {(r["item"], r["kind"]): r for r in rows if r["k"] == 0}
    gate = [r for r in rows if r["k"] == 0]
    print(f"gate: hop0 {sum(r['gate_hop0'] for r in gate)}/{len(gate)}, "
          f"hop1 {sum(r.get('gate_hop1') is True for r in gate)}/{sum('gate_hop1' in r for r in gate)}")
    print(f"construction: touch_hops {sum(r['touch_hops'] for r in rows)}, "
          f"distractor chunks == k_eff {sum(r['distractor_chunks'] == r['k_eff'] for r in rows)}/{len(rows)}, "
          f"min k_eff at k=100: {min((r['k_eff'] for r in rows if r['k'] == 100), default=None)}")
    subsets = {
        "all": lambda r: True,
        "needs_exp": lambda r: not base[(r["item"], r["kind"])]["hop2_pool0"],
        "overlap": lambda r: r["hop2_q_overlap"],
        "no_overlap": lambda r: not r["hop2_q_overlap"],
    }
    summary = {"gate": {"hop0": [sum(r["gate_hop0"] for r in gate), len(gate)],
                        "hop1": [sum(r.get("gate_hop1") is True for r in gate), sum("gate_hop1" in r for r in gate)]}}
    hdr = (f"{'kind':6s} {'subset':10s} {'cond':7s} {'k':>3s} {'n':>3s} {'hop1':>5s} {'h2_r0':>5s} {'name∈T':>6s} "
           f"{'T_rank':>6s} {'df':>4s} {'h2补回':>6s} {'nameRk≤2':>8s} {'reach':>6s} {'distExp':>7s}")
    print(hdr)
    groups = defaultdict(list)
    for r in rows:
        for s, f in subsets.items():
            if r["kind"] == "chain" or s == "all":
                if f(r):
                    groups[(r["kind"], s, r["cond"], r["k"])].append(r)
    for key in sorted(groups, key=lambda x: (x[0], list(subsets).index(x[1]), x[2], x[3])):
        g = groups[key]
        n = len(g)
        miss0 = [r for r in g if not r["hop2_pool0"]]
        tr = [r["name_term_rank"] for r in g if r["name_term_rank"]]
        s = {"n": n, "hop1_pool": pct(sum(r["hop1_pool"] for r in g), n),
             "hop2_pool0": pct(sum(r["hop2_pool0"] for r in g), n),
             "name_term": pct(sum(r["name_term"] for r in g), n),
             "name_term_rank_median": statistics.median(tr) if tr else None,
             "name_df_mean": round(statistics.mean(r["name_df"] for r in g), 1),
             "hop2_recover": pct(sum(r["hop2_exp"] for r in miss0), len(miss0)), "hop2_missing_r0": len(miss0),
             "hop2_name_rank_le2": pct(sum((r["hop2_name_rank"] or 99) <= 2 for r in miss0), len(miss0)),
             "hop2_reach": pct(sum(r["hop2_reach"] for r in g), n),
             "distractors_exp_mean": round(statistics.mean(r["distractors_exp"] for r in g), 1)}
        summary["/".join(map(str, key))] = s
        f = lambda v: "  -  " if v is None else f"{v:5.1f}" if isinstance(v, float) else f"{v:5d}"
        print(f"{key[0]:6s} {key[1]:10s} {key[2]:7s} {key[3]:3d} {n:3d} {f(s['hop1_pool'])} {f(s['hop2_pool0'])} "
              f"{f(s['name_term']):>6s} {f(s['name_term_rank_median']):>6s} {s['name_df_mean']:4.0f} "
              f"{f(s['hop2_recover']):>6s} {f(s['hop2_name_rank_le2']):>8s} {f(s['hop2_reach']):>6s} "
              f"{s['distractors_exp_mean']:7.1f}")
    # paired: reach at k=0 vs each k, fan-out vs control at the same k
    idx = {(r["item"], r["kind"], r["cond"], r["k"]): r for r in rows}
    for kind in ("chain", "direct"):
        for k in sorted({r["k"] for r in rows if r["k"] > 0}):
            items = sorted({r["item"] for r in rows if r["kind"] == kind})
            a = [idx[(i, kind, "fanout", 0)]["hop2_reach"] for i in items]
            z = [idx[(i, kind, "fanout", k)]["hop2_reach"] for i in items]
            c = [idx[(i, kind, "control", k)]["hop2_reach"] for i in items]
            b1, c1 = sum(x and not y for x, y in zip(a, z)), sum(y and not x for x, y in zip(a, z))
            b2, c2 = sum(x and not y for x, y in zip(c, z)), sum(y and not x for x, y in zip(c, z))
            print(f"{kind} reach k=0 -> fan-out k={k}: lost {b1}, gained {c1}, p={mcnemar(b1, c1):.4f} | "
                  f"control k={k} vs fan-out: lost {b2}, gained {c2}, p={mcnemar(b2, c2):.4f}")
            summary[f"paired/{kind}/{k}"] = {"vs_k0": [b1, c1, mcnemar(b1, c1)], "vs_control": [b2, c2, mcnemar(b2, c2)]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
