"""LoCoMo: replace JEV with a general LLM as the evidence selector, on fixed candidate pools.

Pools (per question, same size N = size of the real SAG-Mem candidate pool, ~97 chunks):
  sag   the real run's pool: BM25 top-50 + expansion candidates (from the saved sag2_trace)
  rrf   BM25+dense RRF top-N, no expansion
The LLM sees the question and all N chunks (shuffled, fixed seed, short ids) in one call and scores
each chunk 0-10 for how much it is needed to answer. Top-20 / top-10 by score (ties: pool order).
Prompt is generic (no dataset rules). Responses are cached per (qid, pool) for resume.

Usage: python scripts/locomo_select.py --convs conv-26 [--pools sag,rrf] [--model gpt-4o-mini] [--workers 8]
"""
import argparse
import json
import random
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import locomo_fusion as lf  # noqa: E402

ROOT = lf.ROOT
PRICE = {"gpt-4o-mini": (0.15, 0.60)}  # $ per M input / output tokens

SYSTEM = """You select evidence for a question-answering system over a long chat history between two people.
You will get a question and numbered passages from the history (each line starts with the speaker and the message date).
Rate every passage from 0 to 10 by how much it is needed to answer the question:
10 = directly states (part of) the answer;
7-9 = needed evidence that is incomplete alone, e.g. one of several facts the answer combines or counts, or a fact that
      identifies a person, thing, event or date the question depends on;
4-6 = useful context that makes the answer more certain (e.g. dates or follow-ups of the same event);
1-3 = same topic but not needed;
0 = unrelated.
Questions may need several passages from different dates; rate each passage on its own merit.
Return JSON only: {"scores": {"<id>": <0-10>, ...}} with an entry for every id."""


def env():
    values = {}
    for line in open(ROOT / ".env"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            values[k.strip()] = v.strip().strip('"').strip("'")
    return values["OPENAI_BASE_URL"].rstrip("/"), values["OPENAI_API_KEY"]


def chat(base, key, model, user):
    body = json.dumps({"model": model, "temperature": 0, "response_format": {"type": "json_object"},
                       "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}).encode()
    for attempt in range(8):
        try:
            req = urllib.request.Request(base + "/chat/completions", data=body, headers={
                "Authorization": "Bearer " + key, "Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=300))
            return r["choices"][0]["message"]["content"], r.get("usage", {})
        except (urllib.error.URLError, TimeoutError, KeyError, ConnectionError, json.JSONDecodeError) as e:
            if getattr(e, "code", None) in (400, 401, 403):
                raise
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError("chat failed after retries")


def pools_for(convs):
    """Yield (qid, gold, pools{name: [cid,...]}, text{cid: str}, tok{cid: int}, query) for the given conversations."""
    with tempfile.TemporaryDirectory(dir="/dev/shm") as workdir:
        for sample in lf.DATA:
            sid = sample["sample_id"]
            if sid not in convs:
                continue
            history = lf._locomo_history(sample, "text")
            corpus, mapping = lf._corpus(lf.chunk_history(history, lf.MSGS), lf.sag2_package.normalize_chunk)
            view = lf.sag2_package.CorpusIndex(Path(workdir) / f"{sid}.sqlite", corpus, history.digest).query_view()
            cids = sorted(int(c) for c in mapping)
            text = {int(c): m["content"] for c, m in mapping.items()}
            tok = {int(c): int(m["token_count"]) for c, m in mapping.items()}
            by_msg = defaultdict(set)
            for c, m in mapping.items():
                for s in m["sources"]:
                    by_msg[s["message_id"]].add(int(c))
            qs = [(f"{sid}:{p}", qa) for p, qa in enumerate(sample["qa"]) if qa["category"] in (1, 2)]
            qs = [(qid, qa) for qid, qa in qs if qid in lf.RUN]
            E = np.load(lf.IDX / f"{sid}_{history.digest[:12]}_chunks.f16.npy").astype(np.float32)
            Q = np.load(lf.IDX / f"{sid}_q.f16.npy").astype(np.float32)
            for qi, (qid, qa) in enumerate(qs):
                gold = set()
                for mid in qa.get("evidence", []):
                    gold |= by_msg.get(mid, set())
                if not gold:
                    continue
                run = lf.RUN[qid]
                query = run["query"]["text"]
                bm25 = [h["id"] for h in view.retrieve(view.match_query(query), set(), 100000)]
                dense = [cids[i] for i in np.argsort(-(E @ Q[qi]))]
                fused = lf.rrf(bm25[:500], dense[:500])
                sag_pool = list(dict.fromkeys(i for st in run["backend_stats"]["sag2_trace"]
                                              for i in st.get("candidate_ids", [])))
                yield qid, qa["category"], gold, {"sag": sag_pool, "rrf": fused[:len(sag_pool)]}, text, tok, query


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--convs", required=True)
    ap.add_argument("--pools", default="sag,rrf")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    convs, pools = set(args.convs.split(",")), args.pools.split(",")
    out_dir = ROOT / "results" / "locomo_select" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rows.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["qid"], r["pool"]) for r in map(json.loads, open(out_path))}
    base, key = env()
    lock = threading.Lock()
    jobs = []
    for qid, cat, gold, pool_map, text, tok, query in pools_for(convs):
        for p in pools:
            if (qid, p) not in done:
                jobs.append((qid, cat, gold, p, pool_map[p], text, tok, query))
    print(f"{len(jobs)} calls", flush=True)

    def work(job):
        qid, cat, gold, p, pool, text, tok, query = job
        order = list(pool)
        random.Random(qid).shuffle(order)
        label = {c: str(i + 1) for i, c in enumerate(order)}
        user = f"Question: {query}\n\nPassages:\n" + "\n\n".join(f"[{label[c]}]\n{text[c]}" for c in order)
        usage, attempts = {"prompt_tokens": 0, "completion_tokens": 0}, 0
        for attempts in range(1, 4):  # retry when the model returns scores for <90% of the passages
            content, u = chat(base, key, args.model, user if attempts == 1 else
                              user + f"\n\nScore ALL {len(order)} passages (ids 1 to {len(order)}), including 0s.")
            usage["prompt_tokens"] += u.get("prompt_tokens", 0)
            usage["completion_tokens"] += u.get("completion_tokens", 0)
            try:
                raw = json.loads(content).get("scores", {})
            except (json.JSONDecodeError, AttributeError):
                raw = {}
            if not isinstance(raw, dict):
                raw = {}
            if sum(label[c] in raw for c in pool) >= 0.9 * len(pool):
                break
        scores = {}
        for c in pool:
            v = raw.get(label[c])
            try:
                scores[c] = float(v)
            except (TypeError, ValueError):
                scores[c] = -1.0
        ranked = sorted(pool, key=lambda c: (-scores[c], pool.index(c)))
        row = {"qid": qid, "category": cat, "pool": p, "gold": sorted(gold), "pool_size": len(pool),
               "gold_in_pool": sorted(gold & set(pool)), "ranked": ranked, "scores": [scores[c] for c in ranked],
               "missing_scores": sum(s < 0 for s in scores.values()),
               "tokens20": sum(tok[c] for c in ranked[:20]), "usage": usage, "attempts": attempts,
               "raw_tail": content[-300:]}
        with lock:
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
        return usage

    t0, tin, tout = time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as ex:
        for i, u in enumerate(ex.map(work, jobs), 1):
            tin += u.get("prompt_tokens", 0)
            tout += u.get("completion_tokens", 0)
            if i % 20 == 0 or i == len(jobs):
                pi, po = PRICE.get(args.model, (0, 0))
                print(f"{i}/{len(jobs)}  in {tin} out {tout}  ${(tin * pi + tout * po) / 1e6:.4f}  {time.time() - t0:.0f}s",
                      flush=True)


if __name__ == "__main__":
    main()
