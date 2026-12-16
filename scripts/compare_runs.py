"""Compare two runs over the same questions: J / F1 / B1, abstentions, answer length, grade flips, McNemar.

Usage: python scripts/compare_runs.py BASE.jsonl NEW.jsonl
"""
import json
import math
import sys

CATS = {"1": "multi-hop", "2": "temporal"}
ABSTAIN = ("no information available", "not mentioned", "no mention", "not available", "no information")


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows[r["question_id"]] = r
    return {k: v for k, v in rows.items() if v.get("status") == "succeeded"}


def mcnemar(b, c):
    # exact two-sided binomial test on discordant pairs
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main(base_path, new_path):
    base, new = load(base_path), load(new_path)
    common = sorted(set(base) & set(new))
    print(f"questions: base {len(base)}, new {len(new)}, common {len(common)}")
    for cat in ("1", "2", None):
        ids = [q for q in common if cat is None or base[q]["target"]["category"] == cat]
        name = CATS.get(cat, "all")
        out = []
        for label, run in (("base", base), ("new", new)):
            rs = [run[q] for q in ids]
            j = sum(r["grade"] is True for r in rs) / len(rs) * 100
            f1 = sum(r.get("locomo_rule_score", 0) for r in rs) / len(rs) * 100
            b1 = sum(r.get("bleu1", 0) for r in rs) / len(rs) * 100
            ab = sum(any(t in r["hypothesis"].lower() for t in ABSTAIN) for r in rs)
            words = sum(len(r["hypothesis"].split()) for r in rs) / len(rs)
            ci = 1.96 * math.sqrt(j / 100 * (1 - j / 100) / len(rs)) * 100
            out.append(f"  {label:4s} J {j:6.2f} ±{ci:.1f}  F1 {f1:5.2f}  B1 {b1:5.2f}  abstain {ab:3d}  words {words:5.1f}")
        b = sum(base[q]["grade"] and not new[q]["grade"] for q in ids)
        c = sum(not base[q]["grade"] and new[q]["grade"] for q in ids)
        print(f"{name} (n={len(ids)})")
        print("\n".join(out))
        print(f"  flips: right->wrong {b}, wrong->right {c}, McNemar exact p={mcnemar(b, c):.4f}")
    tok = lambda run, k: sum(run[q].get(k, 0) or 0 for q in common)
    for label, run in (("base", base), ("new", new)):
        rin, rout = tok(run, "reader_prompt_tokens"), tok(run, "reader_completion_tokens")
        gin, gout = tok(run, "grader_prompt_tokens"), tok(run, "grader_completion_tokens")
        cost = (rin + gin) * 0.15e-6 + (rout + gout) * 0.60e-6
        print(f"{label}: reader {rin}/{rout} tok, judge {gin}/{gout} tok, reader+judge list ${cost:.3f}"
              f" (${cost / len(common) * 100:.3f}/100q)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
