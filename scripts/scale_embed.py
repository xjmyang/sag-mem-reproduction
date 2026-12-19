"""Embed every unique LongMemEval chunk text (and every question) with text-embedding-3-small.

Reads results/indexes/scale/texts_*.jsonl and <ds>/*.json.gz written by scale_build.py.
Writes results/indexes/scale/store.sqlite (t: chunk hash -> text, erow; e: date-free text -> erow) and
emb.f16.npy (float16 [erows, 1536], L2-normalised),
plus q_emb.json (qid -> row in qemb.f16). Resumable. Usage is logged to results/scale_stage0/embedding_usage.json.

Key and endpoint: OPENAI_API_KEY_EMB and OPENAI_BASE_URL from .env (never printed).
Hard cap: aborts before sending anything if the estimated cost exceeds CAP_USD.

Usage: python scripts/scale_embed.py [--estimate] [--priority qid_file]
"""
import glob
import gzip
import hashlib
import http.client
import json
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results/indexes/scale"
MODEL, DIM = "text-embedding-3-small", 1536
PRICE_PER_M = 0.02
CAP_USD = 5.0
MAX_CHARS = 24000          # ~6k tokens; the model's limit is 8,191
BATCH_CHARS = 100000       # ~25k tokens per request (the relay rate-limits large requests)
WORKERS = 2
DATE = re.compile(r"^(\S+) \(date: .*?\): ", re.M)


def env():
    values = {}
    for line in open(ROOT / ".env"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            values[k.strip()] = v.strip().strip('"').strip("'")
    return values["OPENAI_BASE_URL"].rstrip("/"), values["OPENAI_API_KEY_EMB"]


def build_store():
    db = sqlite3.connect(DIR / "store.sqlite", timeout=600)
    db.execute("PRAGMA journal_mode=WAL")  # readers (scale_variants) must not block commits
    db.execute("CREATE TABLE IF NOT EXISTS t (h TEXT PRIMARY KEY, row INTEGER UNIQUE, text TEXT, done INTEGER DEFAULT 0)")
    n = db.execute("SELECT COUNT(*) FROM t").fetchone()[0]
    for path in sorted(glob.glob(str(DIR / "texts_*.jsonl"))):
        for line in open(path):
            if not line.strip():
                continue
            rec = json.loads(line)
            if db.execute("SELECT 1 FROM t WHERE h=?", (rec["h"],)).fetchone():
                continue
            db.execute("INSERT INTO t (h,row,text) VALUES (?,?,?)", (rec["h"], n, rec["text"]))
            n += 1
    db.commit()
    # Chunk text starts each message with "speaker (date: ...): ". The same filler session carries different
    # dates in different haystacks, so embed the date-free text: 1.69M chunks -> ~0.33M unique embeddings.
    db.execute("CREATE TABLE IF NOT EXISTS e (eh TEXT PRIMARY KEY, erow INTEGER UNIQUE, text TEXT, done INTEGER DEFAULT 0)")
    cols = [r[1] for r in db.execute("PRAGMA table_info(t)")]
    if "erow" not in cols:
        db.execute("ALTER TABLE t ADD COLUMN erow INTEGER")
    m = db.execute("SELECT COUNT(*) FROM e").fetchone()[0]
    pending = db.execute("SELECT h, text FROM t WHERE erow IS NULL").fetchall()
    for h, text in pending:
        stripped = DATE.sub(r"\1: ", text)
        eh = hashlib.sha1(stripped.encode()).hexdigest()
        got = db.execute("SELECT erow FROM e WHERE eh=?", (eh,)).fetchone()
        if got is None:
            db.execute("INSERT INTO e (eh,erow,text) VALUES (?,?,?)", (eh, m, stripped))
            got = (m,)
            m += 1
        db.execute("UPDATE t SET erow=? WHERE h=?", (got[0], h))
    db.commit()
    return db


def questions():
    out = {}
    for path in sorted(glob.glob(str(DIR / "lme_*" / "*.json.gz"))):
        meta = json.load(gzip.open(path))
        out[meta["qid"]] = meta["query"]
    return out


_ENC = None


def clip(t, max_tokens=8000):
    """Truncate to the model's input limit (8191 tokens); a few chunks exceed it."""
    global _ENC
    t = t[:MAX_CHARS]
    if len(t) < 8000:
        return t
    if _ENC is None:
        import tiktoken
        _ENC = tiktoken.get_encoding("cl100k_base")
    ids = _ENC.encode(t, disallowed_special=())
    return t if len(ids) <= max_tokens else _ENC.decode(ids[:max_tokens])


def post(base, key, texts, usage, lock):
    texts = [clip(t) for t in texts]
    body = json.dumps({"model": MODEL, "input": texts}).encode()
    for attempt in range(12):
        try:
            req = urllib.request.Request(base + "/embeddings", data=body, headers={
                "Authorization": "Bearer " + key, "Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=180))
            with lock:
                usage["tokens"] += r["usage"]["total_tokens"]
                usage["requests"] += 1
            vecs = np.array([d["embedding"] for d in sorted(r["data"], key=lambda d: d["index"])], dtype=np.float32)
            return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        except (urllib.error.URLError, TimeoutError, KeyError, http.client.HTTPException, ConnectionError, json.JSONDecodeError) as e:
            code = getattr(e, "code", None)
            if code in (400, 401, 403):
                raise
            time.sleep(min(60, 2 ** attempt) if code != 429 else min(120, 5 * (attempt + 1)))
    raise RuntimeError("embedding request failed after retries")


def batches(items):
    batch, size = [], 0
    for item in items:
        n = min(len(item[1]), MAX_CHARS)
        if batch and (size + n > BATCH_CHARS or len(batch) >= 512):
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += n
    if batch:
        yield batch


def main():
    db = build_store()
    total = db.execute("SELECT COUNT(*) FROM e").fetchone()[0]
    todo_chars = db.execute("SELECT COALESCE(SUM(MIN(LENGTH(text), ?)),0) FROM e WHERE done=0", (MAX_CHARS,)).fetchone()[0]
    qs = questions()
    qpath = DIR / "q_emb.json"
    qdone = json.loads(qpath.read_text()) if qpath.exists() else {}
    q_todo = {k: v for k, v in qs.items() if k not in qdone}
    est_tokens = (todo_chars + sum(map(len, q_todo.values()))) / 4
    est = est_tokens / 1e6 * PRICE_PER_M
    print(f"chunks {db.execute('SELECT COUNT(*) FROM t').fetchone()[0]}, unique date-free texts {total}, "
          f"to embed {db.execute('SELECT COUNT(*) FROM e WHERE done=0').fetchone()[0]}, "
          f"questions to embed {len(q_todo)}, est tokens {est_tokens/1e6:.1f}M, est cost ${est:.2f}", flush=True)
    if "--estimate" in sys.argv:
        return
    if est > CAP_USD:
        sys.exit(f"estimated ${est:.2f} exceeds cap ${CAP_USD}")
    base, key = env()
    usage = {"tokens": 0, "requests": 0}
    usage_path = ROOT / "results/scale_stage0/embedding_usage.json"
    prev = json.loads(usage_path.read_text()) if usage_path.exists() else {"tokens": 0, "requests": 0}
    lock = threading.Lock()

    path = DIR / "emb.f16.npy"
    if not path.exists():
        np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(total, DIM)).flush()
    elif np.load(path, mmap_mode="r").shape[0] != total:  # store grew after an earlier run: extend
        old = np.load(path, mmap_mode="r")
        new = np.lib.format.open_memmap(DIR / "emb.f16.next.npy", mode="w+", dtype=np.float16, shape=(total, DIM))
        new[: old.shape[0]] = old
        new.flush()
        del old, new
        (DIR / "emb.f16.next.npy").rename(path)
    emb = np.lib.format.open_memmap(path, mode="r+")

    rows = db.execute("SELECT erow, text FROM e WHERE done=0 ORDER BY erow").fetchall()
    if "--priority" in sys.argv:  # embed question by question (M then S history of each qid), then the rest
        order, seen = [], set()
        for qid in Path(sys.argv[sys.argv.index("--priority") + 1]).read_text().split():
            for ds in ("lme_m", "lme_s"):
                meta = json.load(gzip.open(DIR / ds / f"{qid}.json.gz"))
                hs = [c["h"] for c in meta["chunks"].values()]
                for (er,) in db.execute(f"SELECT DISTINCT erow FROM t WHERE h IN ({','.join('?' * len(hs))})", hs):
                    if er not in seen:
                        seen.add(er)
                        order.append(er)
        rank = {er: i for i, er in enumerate(order)}
        rows.sort(key=lambda r: rank.get(r[0], len(order) + r[0]))
    t0, finished = time.time(), 0

    def work(batch):
        return batch, post(base, key, [t for _, t in batch], usage, lock)

    def save_usage():
        total_usage = {"model": MODEL, "tokens": prev["tokens"] + usage["tokens"],
                       "requests": prev["requests"] + usage["requests"]}
        total_usage["cost_usd"] = round(total_usage["tokens"] / 1e6 * PRICE_PER_M, 4)
        usage_path.write_text(json.dumps(total_usage, indent=1))
        return total_usage

    try:  # record usage even if a request fails
        with ThreadPoolExecutor(WORKERS) as pool:
            futures = [pool.submit(work, b) for b in batches(rows)]
            try:
                for fut in as_completed(futures):
                    batch, vecs = fut.result()
                    for (row, _), v in zip(batch, vecs, strict=True):
                        emb[row] = v.astype(np.float16)
                    db.executemany("UPDATE e SET done=1 WHERE erow=?", [(row,) for row, _ in batch])
                    db.commit()
                    finished += len(batch)
                    if finished // 10000 != (finished - len(batch)) // 10000:
                        emb.flush()
                        u = save_usage()
                        print(f"{finished}/{len(rows)} chunks, {u['tokens']/1e6:.1f}M tokens, ${u['cost_usd']:.2f}, "
                              f"{time.time()-t0:.0f}s", flush=True)
            except BaseException:
                for f in futures:  # don't let queued requests run (and bill) after a failure
                    f.cancel()
                raise
    finally:
        emb.flush()
        save_usage()

    # Questions
    if q_todo:
        ids = list(q_todo)
        qemb_path = DIR / "qemb.f16.npy"
        old = np.load(qemb_path) if qemb_path.exists() else np.zeros((0, DIM), np.float16)
        vecs = [post(base, key, [q_todo[i] for i in ids[s:s + 256]], usage, lock) for s in range(0, len(ids), 256)]
        new = np.concatenate([old, np.concatenate(vecs).astype(np.float16)])
        np.save(qemb_path, new)
        for j, i in enumerate(ids):
            qdone[i] = old.shape[0] + j
        qpath.write_text(json.dumps(qdone))
    print("done", save_usage(), flush=True)


if __name__ == "__main__":
    main()
