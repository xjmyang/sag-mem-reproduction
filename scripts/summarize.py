"""Summarize a SAG-Mem run.jsonl: accuracy per LoCoMo category with 95% CI, token usage and $ cost.

Prices (USD per 1M tokens) are list prices, not relayrouter's actual bill:
  gpt-4o-mini input 0.15 / cached input 0.075 / output 0.60; JEV input 0.042 (paper pricing.json).
Usage: .venv/bin/python -I scripts/summarize.py results/pilot/sag-mem/run.jsonl [...]
"""
import json
import math
import sys
from collections import defaultdict

PRICE = {"in": 0.15e-6, "cached": 0.075e-6, "out": 0.60e-6, "jev_in": 0.042e-6, "jev_out": 0.0}
CATS = {"1": "multi_hop", "2": "temporal", "3": "open_domain", "4": "single_hop", "5": "adversarial"}


def is_correct(grade):
    if isinstance(grade, dict):
        for key in ("correct", "is_correct", "label", "verdict", "score"):
            if key in grade:
                v = grade[key]
                return v is True or v == 1 or str(v).upper() in ("CORRECT", "TRUE", "YES", "1")
    return bool(grade) if isinstance(grade, (bool, int)) else None


def cached(row, role):
    for call in reversed(row.get("api_calls") or []):
        if call.get("stage") == role and call.get("status") == "succeeded":
            return ((call.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return 0


def main(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows[r["question_id"]] = r  # last record wins (resume)
    acc = defaultdict(lambda: [0, 0])
    tok = defaultdict(float)
    failed = 0
    for r in rows.values():
        if r.get("status") == "failed" or r.get("error"):
            failed += 1
            continue
        cat = CATS.get(str(r["question_type"]), str(r["question_type"]))
        c = is_correct(r.get("grade"))
        if c is None:
            failed += 1
            continue
        acc[cat][0] += int(c)
        acc[cat][1] += 1
        for role, prefix in (("reader", "reader"), ("judge", "grader")):
            tok[f"{role}_in"] += r.get(f"{prefix}_prompt_tokens") or 0
            tok[f"{role}_cached"] += cached(r, role)
            tok[f"{role}_out"] += r.get(f"{prefix}_completion_tokens") or 0
        jev = (r.get("backend_stats") or {}).get("jev_usage") or {}
        tok["jev_in"] += jev.get("input_tokens", 0)
        tok["jev_out"] += jev.get("output_tokens", 0)
        tok["jev_requests"] += jev.get("requests", 0)
        tok["retrieval_s"] += r.get("retrieval_duration") or 0
    n = sum(v[1] for v in acc.values())
    print(f"== {path}\nrecords={len(rows)} graded={n} failed/ungraded={failed}")
    for cat, (k, m) in sorted(acc.items()):
        p = k / m
        half = 1.96 * math.sqrt(p * (1 - p) / m)
        print(f"  {cat:12s} {k:4d}/{m:<4d} = {100 * p:6.2f}  (95% CI ±{100 * half:.1f})")
    k = sum(v[0] for v in acc.values())
    if n:
        print(f"  {'all':12s} {k:4d}/{n:<4d} = {100 * k / n:6.2f}")
    cost = {}
    for role in ("reader", "judge"):
        unc = tok[f"{role}_in"] - tok[f"{role}_cached"]
        cost[role] = unc * PRICE["in"] + tok[f"{role}_cached"] * PRICE["cached"] + tok[f"{role}_out"] * PRICE["out"]
    cost["jev"] = tok["jev_in"] * PRICE["jev_in"] + tok["jev_out"] * PRICE["jev_out"]
    total = sum(cost.values())
    print("  tokens:", {k: int(v) for k, v in tok.items() if k != "retrieval_s"})
    if n:
        per100 = {k: round(v / n * 100, 4) for k, v in cost.items()}
        print(f"  cost total=${total:.4f}  per100q={per100} (sum ${total / n * 100:.4f})")
        print(f"  mean retrieval latency {tok['retrieval_s'] / n:.2f}s, JEV requests/q {tok['jev_requests'] / n:.2f}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
