"""Stage-1 noise report: real SAG-Mem runs on noise-injected LoCoMo vs the clean full run.

For each run, restricted to questions present in that run (and compared on the same ids to the
clean run results/full/sag-mem/run.jsonl):
  J (LLM judge), top-20 message recall (gold evidence turns inside the 20 chunks given to the reader),
  all-gold rate, abstentions, and cost split by role at list prices:
  JEV $0.042/M (input+output), gpt-4o-mini $0.15/M in, $0.60/M out.

Usage: python scripts/noise_stage1_report.py LABEL=PATH [LABEL=PATH ...]
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TYPES = {l["qid"]: l["type"] for l in json.load(open(ROOT / "data/questions/multi_hop_types.json"))["labels"]}
ABSTAIN = ("no information available", "not mentioned", "no mention", "not available", "no information")


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("status") == "succeeded":
            rows[r["question_id"]] = r
    return rows


def qtype(r):
    return "temporal" if r["target"]["category"] == "2" else "multi_hop"


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def stats(rows):
    n = len(rows)
    j = sum(r["grade"] is True for r in rows) / n
    valid = [r for r in rows if r.get("top20_message_recall") is not None]
    rec = sum(r["top20_message_recall"] for r in valid) / max(1, len(valid))
    allg = sum(r["top20_message_recall"] == 1 for r in valid) / max(1, len(valid))
    ab = sum(any(t in r["hypothesis"].lower() for t in ABSTAIN) for r in rows)
    # grounded J: judged correct AND at least one gold evidence turn was in the reader's 20 chunks.
    # Needed because renamed distractors make other people's facts "true" for the target speakers.
    gj = sum(r["grade"] is True and (r.get("top20_message_recall") or 0) > 0 for r in rows) / n
    return j, rec, allg, ab, gj


def cost(rows):
    jin = sum(r["backend_stats"]["jev_usage"]["input_tokens"] for r in rows)
    jout = sum(r["backend_stats"]["jev_usage"]["output_tokens"] for r in rows)
    rin = sum(r["reader_prompt_tokens"] or 0 for r in rows)
    rout = sum(r["reader_completion_tokens"] or 0 for r in rows)
    gin = sum(r["grader_prompt_tokens"] or 0 for r in rows)
    gout = sum(r["grader_completion_tokens"] or 0 for r in rows)
    jev = (jin + jout) * 0.042e-6
    reader = rin * 0.15e-6 + rout * 0.60e-6
    judge = gin * 0.15e-6 + gout * 0.60e-6
    return {"jev_tokens": jin + jout, "jev": jev, "reader": reader, "judge": judge, "total": jev + reader + judge}


def main():
    base = load(ROOT / "results/full/sag-mem/run.jsonl")
    out = {}
    for arg in sys.argv[1:]:
        label, path = arg.split("=", 1)
        run = load(path)
        ids = sorted(run)
        print(f"== {label}  ({len(ids)} questions)")
        res = {}
        for typ in ("multi_hop", "temporal"):
            sel = [q for q in ids if qtype(run[q]) == typ]
            if not sel:
                continue
            bj, brec, ball, bab, bgj = stats([base[q] for q in sel])
            nj, nrec, nall, nab, ngj = stats([run[q] for q in sel])
            b = sum(base[q]["grade"] and not run[q]["grade"] for q in sel)
            c = sum(not base[q]["grade"] and run[q]["grade"] for q in sel)
            p = mcnemar(b, c)
            print(f"  {typ:9s} n={len(sel):3d}  J {bj*100:5.1f} -> {nj*100:5.1f}  "
                  f"msg-recall@20 {brec*100:5.1f} -> {nrec*100:5.1f}  all-gold {ball*100:5.1f} -> {nall*100:5.1f}  "
                  f"grounded-J {bgj*100:5.1f} -> {ngj*100:5.1f}  abstain {bab} -> {nab}  flips R->W {b} W->R {c} p={p:.4f}")
            res[typ] = {"n": len(sel), "J_clean": bj, "J_noise": nj, "recall_clean": brec, "recall_noise": nrec,
                        "allgold_clean": ball, "allgold_noise": nall, "gJ_clean": bgj, "gJ_noise": ngj, "abstain_clean": bab, "abstain_noise": nab,
                        "flips_rw": b, "flips_wr": c, "mcnemar_p": p}
            if typ == "multi_hop":
                for sub in ("aggregation", "comparison", "chain"):
                    s2 = [q for q in sel if TYPES.get(q) == sub]
                    if s2:
                        bj2, brec2, _, _, bgj2 = stats([base[q] for q in s2])
                        nj2, nrec2, _, _, ngj2 = stats([run[q] for q in s2])
                        print(f"    {sub:11s} n={len(s2):3d}  J {bj2*100:5.1f} -> {nj2*100:5.1f}  "
                              f"grounded-J {bgj2*100:5.1f} -> {ngj2*100:5.1f}  "
                              f"msg-recall@20 {brec2*100:5.1f} -> {nrec2*100:5.1f}")
                        res[sub] = {"n": len(s2), "J_clean": bj2, "J_noise": nj2,
                                    "recall_clean": brec2, "recall_noise": nrec2,
                                    "gJ_clean": bgj2, "gJ_noise": ngj2}
        cn, cb = cost([run[q] for q in ids]), cost([base[q] for q in ids])
        per = lambda c: {k: (v / len(ids) * 100 if k != "jev_tokens" else v / len(ids)) for k, v in c.items()}
        pn, pb = per(cn), per(cb)
        print(f"  cost noise: total ${cn['total']:.3f}  per 100q: JEV ${pn['jev']:.3f} reader ${pn['reader']:.3f} "
              f"judge ${pn['judge']:.3f}  (JEV tokens/q {pn['jev_tokens']:.0f})")
        print(f"  cost clean (same q): per 100q: JEV ${pb['jev']:.3f} reader ${pb['reader']:.3f} "
              f"judge ${pb['judge']:.3f}  (JEV tokens/q {pb['jev_tokens']:.0f})")
        lat = sorted(run[q]["retrieval_duration"] for q in ids)
        print(f"  retrieval latency median {lat[len(lat)//2]:.2f}s p90 {lat[int(len(lat)*0.9)]:.2f}s")
        res["cost_noise"], res["cost_clean_same_q"] = cn, cb
        res["latency_median_s"] = lat[len(lat) // 2]
        out[label] = res
    dest = ROOT / "results/noise_stage1/report.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(dest.read_text()) if dest.exists() else {}
    old.update(out)
    dest.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
