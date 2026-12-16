"""Noise experiment, stage 0 (free: no model calls).

For every LoCoMo conversation, append sessions from N other conversations as distractors, renaming
their two speakers to the target's two speakers (speaker field and whole-word mentions in text), so
distractors look like more history between the same two people. Then index with SAG-Mem's own
chunker (3 messages, soft 512 BGE tokens) and SAG2's SQLite BM25, and measure for each question:

  hop0      gold chunks in SAG's first-round BM25 pool (top candidate_k=50)
  rank      BM25 rank of every gold chunk (full ranking)
  hop1*     gold chunks in hop0 pool + one expansion round seeded by an ORACLE judge
            (seeds = gold chunks found in hop0 with score 1.0, padded to seed_k=10 with the
            top-ranked non-gold hop0 chunks at score 0.1). Upper bound on what SAG can reach.

Gate: at noise 0 the hop0 pool must equal the saved trace of the real run for every question,
and the expansion round seeded with the real run's JEV frontier must reproduce its saved hop1 pool.

Usage: python scripts/noise_stage0.py [levels, default 0,1,3,5,9]
"""
import json
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream" / "SAG-Mem-Benchmark"
sys.path.insert(0, str(UP))

from reproduction.experiments.shared.chunk_width import chunk_history  # noqa: E402
from src.backends import sag2_package  # noqa: E402
from src.backends.sag2_adapter import _corpus  # noqa: E402
from src.data.loader import _locomo_history  # noqa: E402

CANDIDATE_K, SEED_K, TERM_LIMIT, MSGS = 50, 10, 20, 3
DATA = json.load(open(ROOT / "data/locomo10.json"))
TYPES = {l["qid"]: l["type"] for l in json.load(open(ROOT / "data/questions/multi_hop_types.json"))["labels"]}
RUN = {}
for line in open(ROOT / "results/full/sag-mem/run.jsonl"):
    row = json.loads(line)
    RUN[row["question_id"]] = row


def speakers(sample):
    c = sample["conversation"]
    return c["speaker_a"], c["speaker_b"]


def sessions(sample):
    c = sample["conversation"]
    keys = sorted((k for k in c if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1]))
    return [(c[k], c.get(k + "_date_time", "")) for k in keys]


def noisy_sample(t, n, targets=None):
    """Target sample t (from targets, default DATA) with sessions of the next n ORIGINAL conversations appended."""
    target = (targets or DATA)[t]
    ta, tb = speakers(target)
    conv = {"speaker_a": ta, "speaker_b": tb}
    sess = list(sessions(target))
    for j in range(1, n + 1):
        d = DATA[(t + j) % len(DATA)]
        da, db = speakers(d)
        pattern = re.compile(rf"\b({re.escape(da)}|{re.escape(db)})\b")
        swap = {da: ta, db: tb}
        for turns, date in sessions(d):
            renamed = [{**turn, "speaker": swap[turn["speaker"]], "dia_id": f"N{j}:{turn['dia_id']}",
                        "text": pattern.sub(lambda m: swap[m.group(1)], str(turn.get("text") or ""))}
                       for turn in turns]
            sess.append((renamed, date))
    for i, (turns, date) in enumerate(sess, 1):
        conv[f"session_{i}"] = turns
        conv[f"session_{i}_date_time"] = date
    return {"sample_id": target["sample_id"], "conversation": conv, "qa": target["qa"]}


def build(sample, workdir):
    history = _locomo_history(sample, "text")
    chunks = chunk_history(history, MSGS)
    corpus, mapping = _corpus(chunks, sag2_package.normalize_chunk)
    index = sag2_package.CorpusIndex(Path(workdir) / f"{sample['sample_id']}.sqlite", corpus, history.digest)
    by_msg = defaultdict(set)
    for cid, item in mapping.items():
        for s in item["sources"]:
            by_msg[s["message_id"]].add(int(cid))
    return index.query_view(), by_msg, len(mapping)


def expand(view, query, expression, seeds, seen):
    terms = view.expansion_terms(query, seeds, TERM_LIMIT)
    if not terms:
        return []
    hits, _ = view.retrieve_expansion(expression, terms, seen, CANDIDATE_K)
    return [h["id"] for h in hits]


def run_level(n, workdir, gate=False):
    rows = []
    mismatches = {"hop0": 0, "hop1": 0, "checked": 0}
    for t, sample in enumerate(DATA):
        view, by_msg, size = build(noisy_sample(t, n), workdir)
        for pos, qa in enumerate(sample["qa"]):
            if qa["category"] not in (1, 2):
                continue
            qid = f"{sample['sample_id']}:{pos}"
            gold = set()
            for mid in qa.get("evidence", []):
                gold |= by_msg.get(mid, set())
            if not gold:
                continue
            query = RUN[qid]["query"]["text"]
            expression = view.match_query(query)
            full = view.retrieve(expression, set(), 100000)
            full_ids = [h["id"] for h in full]
            pool_hits = full[:CANDIDATE_K]
            pool = [h["id"] for h in pool_hits]
            rank = {cid: i + 1 for i, cid in enumerate(full_ids)}
            trace = RUN[qid]["backend_stats"]["sag2_trace"]
            if gate:
                mismatches["checked"] += 1
                if [h["id"] for h in view.retrieve(expression, set(), CANDIDATE_K)] != trace[0]["candidate_ids"]:
                    mismatches["hop0"] += 1
                if len(trace) > 2:
                    jev0 = {s["id"]: s["score"] for s in trace[1]["scores"]}
                    order = [s["id"] for s in trace[1]["scores"]][:SEED_K]
                    by_id = {h["id"]: h for h in view.retrieve(expression, set(), CANDIDATE_K)}
                    seeds = [{**by_id[i], "jev_score": jev0[i]} for i in order if i in by_id]
                    if expand(view, query, expression, seeds, set(trace[0]["candidate_ids"])) != trace[2]["candidate_ids"]:
                        mismatches["hop1"] += 1
            gold_in = [g for g in gold if g in pool]
            filler = [h for h in pool_hits if h["id"] not in gold]
            seeds = ([{**h, "jev_score": 1.0} for h in pool_hits if h["id"] in gold]
                     + [{**h, "jev_score": 0.1} for h in filler])[:SEED_K]
            hop1 = expand(view, query, expression, seeds, set(pool)) if seeds else []
            reach = set(pool) | set(hop1)
            rows.append({"qid": qid, "noise": n, "corpus_chunks": size,
                         "type": "temporal" if qa["category"] == 2 else TYPES.get(qid, "aggregation"),
                         "gold": len(gold), "hop0": len(gold_in), "hop1_oracle": len(gold & reach),
                         "ranks": sorted(rank.get(g, 10 ** 6) for g in gold)})
    return rows, mismatches


def summarize(rows):
    import statistics
    out = defaultdict(dict)
    for (n, typ), group in sorted(_group(rows).items()):
        g = sum(r["gold"] for r in group)
        ranks = sorted(x for r in group for x in r["ranks"])
        out[typ][n] = {
            "questions": len(group), "gold_chunks": g,
            "corpus_chunks_mean": round(statistics.mean(r["corpus_chunks"] for r in group)),
            "hop0_chunk_recall": round(sum(r["hop0"] for r in group) / g, 4),
            "hop0_all_gold_q": round(sum(r["hop0"] == r["gold"] for r in group) / len(group), 4),
            "oracle_hop1_chunk_recall": round(sum(r["hop1_oracle"] for r in group) / g, 4),
            "oracle_hop1_all_gold_q": round(sum(r["hop1_oracle"] == r["gold"] for r in group) / len(group), 4),
            "rank_median": ranks[len(ranks) // 2], "rank_p75": ranks[3 * len(ranks) // 4],
        }
    return out


def _group(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["noise"], r["type"])].append(r)
        if r["type"] != "temporal":
            groups[(r["noise"], "multi_hop_all")].append(r)
    return groups


def main():
    levels = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,1,3,5,9").split(",")]
    out_dir = ROOT / "results" / "noise_stage0"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    with tempfile.TemporaryDirectory(dir="/dev/shm") as workdir:  # SQLite build is ~30x faster off-disk under WSL
        for n in levels:
            Path(workdir + f"/n{n}").mkdir(exist_ok=True)
            rows, mism = run_level(n, workdir + f"/n{n}", gate=(n == 0))
            if n == 0:
                print("gate:", mism, flush=True)
                (out_dir / "gate.json").write_text(json.dumps(mism))
            all_rows.extend(rows)
            import shutil
            shutil.rmtree(workdir + f"/n{n}")
            print(f"noise {n}: {len(rows)} questions", flush=True)
    (out_dir / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in all_rows))
    summary = summarize(all_rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    for typ, levels_ in summary.items():
        print(typ)
        for n, s in levels_.items():
            print(f"  +{n} convs  chunks~{s['corpus_chunks_mean']:5d}  hop0 recall {s['hop0_chunk_recall']:.3f}"
                  f"  all-gold-q {s['hop0_all_gold_q']:.3f}  | oracle+hop1 {s['oracle_hop1_chunk_recall']:.3f}"
                  f"  all-gold-q {s['oracle_hop1_all_gold_q']:.3f}  | rank med {s['rank_median']} p75 {s['rank_p75']}")


if __name__ == "__main__":
    main()
