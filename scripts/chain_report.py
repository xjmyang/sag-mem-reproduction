"""Report for planted chain vs direct questions across noise levels.

Per question (from the run's saved retrieval trace, mapped to chunk ids with SAG's own chunker/index):
  J            LLM judge (Mem0 ACCURACY_PROMPT)
  hop2@20      the hop-2 message (the only one stating the answer) is in the 20 chunks given to the reader
  gJ           grounded J = J and hop2@20
  hop2 via     where the hop-2 chunk first entered the candidate pool: round 0 (BM25 top-50), round 1 (expansion),
               or never
  name term    the bridge entity's name is among the expansion terms SAG derived from its JEV-selected seeds
Chain questions are also split by the clean-corpus BM25 rank of their hop-2 chunk (<= 50: in the first-round pool
without noise; > 50: reachable only through expansion even without noise).

Usage: python scripts/chain_report.py
"""
import json
import math
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from noise_stage0 import build  # noqa: E402

LEVELS = {"n0": ROOT / "data/chain/locomo10_planted.json", "n3": ROOT / "data/noise/planted_n3.json",
          "n9": ROOT / "data/noise/planted_n9.json"}
ITEMS = json.load(open(ROOT / "data/chain/planted/kept_items.json"))
BY_QID = {}
for it in ITEMS:
    BY_QID[it["chain_qid"]] = ("chain", it)
    BY_QID[it["direct_qid"]] = ("direct", it)


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("status") == "succeeded":
            rows[r["question_id"]] = r
    return rows


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def analyse(level, run):
    data = {s["sample_id"]: s for s in json.load(open(LEVELS[level]))}
    out = {}
    with tempfile.TemporaryDirectory(dir="/dev/shm") as wd:
        for sid in sorted({q.split(":")[0] for q in run}):
            _, by_msg, _ = build(data[sid], wd)
            for qid in [q for q in run if q.startswith(sid + ":")]:
                kind, it = BY_QID[qid]
                r = run[qid]
                trace = r["backend_stats"]["sag2_trace"]
                h2 = by_msg[it["hop2_id"]]
                ctx_msgs = {s["message_id"] for e in r["evidence"] for s in e["sources"]}
                via = ("round0" if h2 & set(trace[0]["candidate_ids"]) else
                       "round1" if len(trace) > 2 and h2 & set(trace[2]["candidate_ids"]) else "never")
                terms = [str(t).lower() for t in (trace[2].get("terms") or [])] if len(trace) > 2 else []
                out[qid] = {"kind": kind, "item": it["item"], "J": r["grade"] is True,
                            "hop2_ctx": it["hop2_id"] in ctx_msgs, "hop1_ctx": it["hop1_id"] in ctx_msgs,
                            "via": via, "name_term": it["name"].lower() in terms,
                            "hard": it["rank_chain_hop2"] > 50}
    return out


def pct(x, n):
    return f"{100 * x / n:5.1f}" if n else "  -  "


def main():
    results = {}
    for level in LEVELS:
        path = ROOT / f"results/chain/{level}/run.jsonl"
        if path.exists():
            results[level] = analyse(level, load(path))
    print(f"{'level':5s} {'kind':6s} {'subset':6s} {'n':>3s} {'J':>6s} {'gJ':>6s} {'hop2@20':>8s} "
          f"{'via r0':>7s} {'via r1':>7s} {'never':>6s} {'name term':>9s}")
    summary = {}
    for level, rows in results.items():
        for kind in ("direct", "chain"):
            for subset in ("all", "easy", "hard") if kind == "chain" else ("all",):
                sel = [v for v in rows.values() if v["kind"] == kind
                       and (subset == "all" or v["hard"] == (subset == "hard"))]
                n = len(sel)
                s = {"n": n, "J": sum(v["J"] for v in sel), "gJ": sum(v["J"] and v["hop2_ctx"] for v in sel),
                     "hop2_ctx": sum(v["hop2_ctx"] for v in sel),
                     **{f"via_{w}": sum(v["via"] == w for v in sel) for w in ("round0", "round1", "never")},
                     "name_term": sum(v["name_term"] for v in sel)}
                summary[f"{level}/{kind}/{subset}"] = s
                print(f"{level:5s} {kind:6s} {subset:6s} {n:3d} {pct(s['J'], n):>6s} {pct(s['gJ'], n):>6s} "
                      f"{pct(s['hop2_ctx'], n):>8s} {pct(s['via_round0'], n):>7s} {pct(s['via_round1'], n):>7s} "
                      f"{pct(s['via_never'], n):>6s} {pct(s['name_term'], n):>9s}")
        # paired chain vs direct on the same item
        pairs = defaultdict(dict)
        for v in rows.values():
            pairs[v["item"]][v["kind"]] = v
        both = [p for p in pairs.values() if len(p) == 2]
        b = sum(p["direct"]["J"] and not p["chain"]["J"] for p in both)
        c = sum(not p["direct"]["J"] and p["chain"]["J"] for p in both)
        print(f"      paired J direct-only {b}, chain-only {c}, McNemar p={mcnemar(b, c):.4f}")
        summary[f"{level}/paired"] = {"direct_only": b, "chain_only": c, "p": mcnemar(b, c)}
    # chain degradation across levels (paired on item)
    for lv in ("n3", "n9"):
        if lv in results and "n0" in results:
            a, z = results["n0"], results[lv]
            ids = [q for q in a if q in z and a[q]["kind"] == "chain"]
            b = sum(a[q]["J"] and not z[q]["J"] for q in ids)
            c = sum(not a[q]["J"] and z[q]["J"] for q in ids)
            print(f"chain n0 -> {lv}: R->W {b}, W->R {c}, McNemar p={mcnemar(b, c):.4f}")
            summary[f"chain_n0_to_{lv}"] = {"rw": b, "wr": c, "p": mcnemar(b, c)}
    cost = 0.0
    for level in results:
        for line in open(ROOT / f"results/chain/{level}/run.jsonl"):
            r = json.loads(line)
            if r.get("status") != "succeeded":
                continue
            u = r["backend_stats"]["jev_usage"]
            cost += (u["input_tokens"] + u["output_tokens"]) * 0.042e-6
            cost += ((r["reader_prompt_tokens"] or 0) + (r["grader_prompt_tokens"] or 0)) * 0.15e-6
            cost += ((r["reader_completion_tokens"] or 0) + (r["grader_completion_tokens"] or 0)) * 0.60e-6
    print(f"run cost (succeeded rows, list price): ${cost:.3f}")
    summary["run_cost_usd"] = round(cost, 4)
    (ROOT / "results/chain/report.json").write_text(json.dumps({"summary": summary, "rows": results}, indent=1))


if __name__ == "__main__":
    main()
