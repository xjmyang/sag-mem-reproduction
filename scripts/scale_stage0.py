"""Scale experiment, stage 0 (free: no model calls).

Measure how SAG-Mem's first retrieval round holds up as the per-question history grows, on public
datasets that come in two sizes with identical questions:

  LongMemEval  S (~115k tokens, ~50 sessions)   vs  M (~1.5M tokens, ~500 sessions)
  HaluMem      Medium (~160k tokens per user)   vs  Long (~1M tokens per user)

Histories are indexed with SAG-Mem's own chunker (3 messages, soft 512 BGE tokens) and SAG2's SQLite
BM25, exactly as the upstream LongMemEval runner does. For each question:

  hop0          gold chunks in SAG's first-round BM25 pool (top candidate_k=50)
  ranks         full BM25 rank of every gold chunk
  oracle hop1   gold chunks in hop0 pool + one expansion round seeded by an ORACLE judge (gold chunks
                found in hop0 at score 1.0, padded to seed_k=10 with top non-gold hop0 chunks at 0.1).
                Optimistic upper bound on what SAG's two rounds can put in front of JEV.
  sessions      the same, counted per gold session (a session is hit if any of its chunks is reached)

Gold = LongMemEval turns with has_answer=true (turn level) and answer_session_ids (session level);
HaluMem = sessions holding the question's evidence memory points (session level only).
Abstention questions (LongMemEval *_abs) have no evidence and are skipped.

Usage: [SCALE_STRIDE=k] python scripts/scale_stage0.py lme_s|lme_m|halu_medium|halu_long [limit]
Writes results/scale_stage0/<dataset>/rows.jsonl (appends; resumes by skipping done question ids).
"""
import json
import os
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream" / "SAG-Mem-Benchmark"
sys.path.insert(0, str(UP))

from reproduction.experiments.shared.chunk_width import chunk_history  # noqa: E402
from src.backends import sag2_package  # noqa: E402
from src.backends.sag2_adapter import _corpus  # noqa: E402
from src.data.loader import _lme_history, iter_dataset  # noqa: E402

CANDIDATE_K, SEED_K, TERM_LIMIT, MSGS = 50, 10, 20, 3
FILES = {"lme_s": ROOT / "data/lme/longmemeval_s_cleaned.json",
         "lme_m": ROOT / "data/lme/longmemeval_m_cleaned.json",
         "halu_medium": ROOT / "data/halumem/HaluMem-Medium.jsonl",
         "halu_long": ROOT / "data/halumem/HaluMem-Long.jsonl"}


# ---------------------------------------------------------------- datasets
def lme_units(path):
    """One unit per LongMemEval question: (unit_id, history, [question dicts])."""
    stride = int(os.environ.get("SCALE_STRIDE", "1"))  # LongMemEval-M: every k-th question, for time
    for pos, item in enumerate(iter_dataset(path)):
        qid = str(item["question_id"])
        if qid.endswith("_abs") or pos % stride:
            continue
        history = _lme_history(item)
        gold_msgs = {m.id for s, turns in zip(history.sessions, item["haystack_sessions"], strict=True)
                     for m, t in zip(s.messages, turns, strict=True) if t.get("has_answer") is True}
        gold_sessions = set(map(str, item.get("answer_session_ids") or []))
        yield qid, history, [{"qid": qid, "type": item["question_type"], "query": str(item["question"]),
                              "gold_msgs": gold_msgs, "gold_sessions": gold_sessions}]


def halu_units(path):
    from src.data.loader import parse_time
    from src.harness.benchmark import History, Message, Session
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            user = json.loads(line)
            uid = str(user.get("uuid") or user.get("user_id") or user.get("persona_id") or user["user_name"])
            sessions, questions, mem_to_sessions = [], [], defaultdict(set)
            for pos, sess in enumerate(user["sessions"]):
                sid = f"s{pos}"
                for mp in sess.get("memory_points") or []:
                    mem_to_sessions[mp["memory_content"].strip()].add(sid)
                raw = str(sess.get("start_time") or "")
                msgs = tuple(Message(f"{sid}#t{i}", str(turn["role"]), str(turn["content"]), str(turn["role"]))
                             for i, turn in enumerate(sess.get("dialogue") or []))
                sessions.append(Session(sid, msgs, raw, parse_time(raw), parse_time(raw) is not None))
                for q in sess.get("questions") or []:
                    questions.append(q)
            history = History(uid, tuple(sessions))
            out = []
            for n, q in enumerate(questions):
                gold = set()
                for ev in q.get("evidence") or []:
                    gold |= mem_to_sessions.get(str(ev.get("memory_content", "")).strip(), set())
                out.append({"qid": f"{uid}:{n}", "type": q.get("question_type", "?"), "query": str(q["question"]),
                            "gold_msgs": set(), "gold_sessions": gold, "n_evidence": len(q.get("evidence") or [])})
            yield uid, history, out


# ---------------------------------------------------------------- measurement
def build(history, workdir, name):
    chunks = chunk_history(history, MSGS)
    corpus, mapping = _corpus(chunks, sag2_package.normalize_chunk)
    index = sag2_package.CorpusIndex(Path(workdir) / f"{name}.sqlite", corpus, history.digest)
    by_msg, by_session = defaultdict(set), defaultdict(set)
    for cid, item in mapping.items():
        for s in item["sources"]:
            by_msg[s["message_id"]].add(int(cid))
            by_session[str(s["session_id"])].add(int(cid))
    return index.query_view(), by_msg, by_session, len(mapping)


def expand(view, query, expression, seeds, seen):
    terms = view.expansion_terms(query, seeds, TERM_LIMIT)
    if not terms:
        return []
    hits, _ = view.retrieve_expansion(expression, terms, seen, CANDIDATE_K)
    return [h["id"] for h in hits]


def measure(view, by_msg, by_session, q):
    gold_chunks = set()
    for mid in q["gold_msgs"]:
        gold_chunks |= by_msg.get(mid, set())
    gold_sess = {s: by_session.get(s, set()) for s in q["gold_sessions"] if by_session.get(s)}
    # Seeds: turn-level gold when available, else any chunk of a gold session.
    seed_gold = gold_chunks or set().union(set(), *gold_sess.values())
    expression = view.match_query(q["query"])
    full = view.retrieve(expression, set(), 100000)
    rank = {h["id"]: i + 1 for i, h in enumerate(full)}
    pool_hits = full[:CANDIDATE_K]
    pool = {h["id"] for h in pool_hits}
    filler = [h for h in pool_hits if h["id"] not in seed_gold]
    seeds = ([{**h, "jev_score": 1.0} for h in pool_hits if h["id"] in seed_gold]
             + [{**h, "jev_score": 0.1} for h in filler])[:SEED_K]
    hop1 = set(expand(view, q["query"], expression, seeds, pool)) if seeds else set()
    reach = pool | hop1
    return {
        "gold_chunks": len(gold_chunks), "hop0": len(gold_chunks & pool), "hop1_oracle": len(gold_chunks & reach),
        "ranks": sorted(rank.get(g, 10 ** 6) for g in gold_chunks),
        "gold_sessions": len(gold_sess),
        "sess_hop0": sum(bool(c & pool) for c in gold_sess.values()),
        "sess_hop1_oracle": sum(bool(c & reach) for c in gold_sess.values()),
        "sess_best_rank": sorted(min(rank.get(x, 10 ** 6) for x in c) for c in gold_sess.values()),
    }


def main():
    name = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    out_dir = ROOT / "results" / "scale_stage0" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    done = set()
    if rows_path.exists():
        done = {json.loads(l)["qid"] for l in open(rows_path) if l.strip()}
    units = lme_units(FILES[name]) if name.startswith("lme") else halu_units(FILES[name])
    t0, n_units = time.time(), 0
    with tempfile.TemporaryDirectory(dir="/dev/shm") as workdir, open(rows_path, "a") as out:
        for uid, history, questions in units:
            # Questions without evidence (HaluMem Memory Boundary, LME abstention) have nothing to recall.
            todo = [q for q in questions if q["qid"] not in done and (q["gold_msgs"] or q["gold_sessions"])]
            if not todo:
                continue
            if limit is not None and n_units >= limit:
                break
            t1 = time.time()
            view, by_msg, by_session, size = build(history, workdir, "idx")
            tb = time.time() - t1
            for q in todo:
                row = {"qid": q["qid"], "unit": uid, "type": q["type"], "corpus_chunks": size,
                       "sessions": len(history.sessions), **measure(view, by_msg, by_session, q)}
                if "n_evidence" in q:
                    row["n_evidence"] = q["n_evidence"]
                out.write(json.dumps(row) + "\n")
            out.flush()
            del view
            for p in Path(workdir).iterdir():
                p.unlink() if p.is_file() else shutil.rmtree(p)
            n_units += 1
            print(f"{n_units} {uid} chunks={size} build={tb:.1f}s q={len(todo)} elapsed={time.time()-t0:.0f}s",
                  flush=True)


if __name__ == "__main__":
    main()
