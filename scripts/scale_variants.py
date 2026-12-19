"""Compare retrieval variants of SAG on LongMemEval with an ORACLE judge (free: embeddings already paid).

Every variant hands at most 100 candidates to the judge, like SAG (50 first-round + 50 expansion).
The judge is perfect: it keeps every gold chunk it is shown, and the seeds for expansion are the gold
chunks in the first-round pool at score 1.0, padded to 10 with the pool's best non-gold chunks at 0.1
(same rule as noise_stage0 / scale_stage0). So "reach" = evidence SAG could hand the reader.

Variants (pool = first round, exp = expansion round):
  sag          pool BM25 top-50                 exp SAG lexical expansion (unchanged SAG)
  hyb_sag      pool RRF(BM25, dense) top-50     exp SAG lexical expansion                 (M1)
  hyb_dense    pool RRF top-50                  exp seed-conditioned dense                (M1 + M2)
  hyb_mix      pool RRF top-50                  exp 25 SAG lexical + 25 seed-conditioned dense
  hyb_mix_div  as hyb_mix, at most 3 chunks per session in pool and in exp                (+ A3)
Single-shot baselines with the same perfect judge over 100 candidates (strong hybrid RAG + perfect reranker):
  bm25_100, dense_100, rrf_100
And plain top-20 retrieval without any judge (what a reader would get from simple RAG):
  bm25_20, dense_20, rrf_20

Seed-conditioned dense: for each seed s (ordered as above) the probe is normalize(q + s); per-seed
nearest-chunk lists are interleaved round-robin until the expansion budget is filled.

Usage: python scripts/scale_variants.py lme_s|lme_m SHARD NSHARDS [--only qid_list_file]
Writes results/scale_variants/<ds>/rows_<shard>.jsonl (resumable).
"""
import gzip
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream" / "SAG-Mem-Benchmark"))

from src.backends import sag2_package  # noqa: E402

DIR = ROOT / "results/indexes/scale"
CANDIDATE_K, SEED_K, TERM_LIMIT, EXP_K, RRF_K, SESS_CAP = 50, 10, 20, 50, 60, 3


def rrf(*rankings, k=RRF_K):
    score = {}
    for ranking in rankings:
        for i, cid in enumerate(ranking):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + i + 1)
    return sorted(score, key=lambda c: (-score[c], c))


def take(ranking, n, excluded=(), sess=None, cap=None, counts=None):
    out, counts = [], dict(counts or {})
    for cid in ranking:
        if cid in excluded or cid in out:
            continue
        if cap is not None:
            ss = sess[cid]
            if any(counts.get(s, 0) >= cap for s in ss):
                continue
            for s in ss:
                counts[s] = counts.get(s, 0) + 1
        out.append(cid)
        if len(out) == n:
            break
    return out, counts


def oracle_seeds(pool, gold):
    gold_in = [c for c in pool if c in gold]
    return (gold_in + [c for c in pool if c not in gold])[:SEED_K], set(gold_in)


def sag_expand(view, query, expression, pool, gold, rows_by_id, limit):
    seeds, gold_in = oracle_seeds(pool, gold)
    seed_rows = [{**rows_by_id[c], "jev_score": 1.0 if c in gold_in else 0.1} for c in seeds if c in rows_by_id]
    if not seed_rows:
        return []
    terms = view.expansion_terms(query, seed_rows, TERM_LIMIT)
    if not terms:
        return []
    hits, _ = view.retrieve_expansion(expression, terms, set(pool), limit)
    return [h["id"] for h in hits]


def dense_expand(qv, E, ids, pool, gold, limit, excluded):
    seeds, _ = oracle_seeds(pool, gold)
    if not seeds:
        return []
    pos = {c: i for i, c in enumerate(ids)}
    lists = []
    for s in seeds:
        probe = qv + E[pos[s]]
        probe = probe / np.linalg.norm(probe)
        order = np.argsort(-(E @ probe))
        lists.append([ids[i] for i in order[: limit + len(excluded) + 5]])
    out, seen = [], set(excluded)
    for rank in range(max(map(len, lists))):
        for lst in lists:
            if rank < len(lst) and lst[rank] not in seen:
                seen.add(lst[rank])
                out.append(lst[rank])
                if len(out) == limit:
                    return out
    return out


def interleave(a, b, limit):
    out = []
    for x, y in zip(a, b):
        for c in (x, y):
            if c not in out:
                out.append(c)
    for c in a + b:
        if c not in out:
            out.append(c)
    return out[:limit]


def score(reach, gold_chunks, gold_sess):
    reach = set(reach)
    return {"hit": len(gold_chunks & reach), "all": gold_chunks <= reach,
            "sess_hit": sum(bool(c & reach) for c in gold_sess.values()),
            "sess_all": all(c & reach for c in gold_sess.values())}


def main():
    ds, shard, nshards = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    only = None
    if "--only" in sys.argv:
        only = set(Path(sys.argv[sys.argv.index("--only") + 1]).read_text().split())
    out_name = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "scale_variants"
    out_dir = ROOT / "results" / out_name / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"rows_{shard}.jsonl"
    done = {json.loads(l)["qid"] for l in open(out_path)} if out_path.exists() else set()
    store = sqlite3.connect(DIR / "store.sqlite", timeout=600)
    emb = np.load(DIR / "emb.f16.npy", mmap_mode="r")
    qemb = np.load(DIR / "qemb.f16.npy")
    qrow = json.loads((DIR / "q_emb.json").read_text())
    metas = sorted((DIR / ds).glob("*.json.gz"))
    t0, n, skipped = time.time(), 0, 0
    with tempfile.TemporaryDirectory(dir="/dev/shm") as work, open(out_path, "a") as out:
        for k, path in enumerate(metas):
            if k % nshards != shard:
                continue
            meta = json.load(gzip.open(path))
            qid = meta["qid"]
            if qid in done or (only is not None and qid not in only):
                continue
            chunks = meta["chunks"]
            ids = sorted(int(c) for c in chunks)
            hashes = [chunks[str(c)]["h"] for c in ids]
            row_of = dict(store.execute(
                f"SELECT h, erow FROM t WHERE h IN ({','.join('?' * len(hashes))})", hashes).fetchall())
            erows = sorted(set(row_of.values()))
            ready = store.execute(f"SELECT COUNT(*) FROM e WHERE done=1 AND erow IN ({','.join('?' * len(erows))})",
                                  erows).fetchone()[0]
            if ready < len(erows) or qid not in qrow:
                skipped += 1
                continue  # embeddings for this question not finished yet; a later run picks it up
            text_of = dict(store.execute(
                f"SELECT h, text FROM t WHERE h IN ({','.join('?' * len(hashes))})", hashes).fetchall())
            corpus = [{"title": "Conversation", "text": text_of[h], "idx": str(c)} for c, h in zip(ids, hashes)]
            idx_path = Path(work) / "idx.sqlite"
            idx_path.unlink(missing_ok=True)
            view = sag2_package.CorpusIndex(idx_path, corpus, meta["digest"]).query_view()
            E = np.asarray(emb[[row_of[h] for h in hashes]], dtype=np.float32)
            qv = qemb[qrow[qid]].astype(np.float32)
            sess = {c: chunks[str(c)]["sess"] for c in ids}

            gold_msgs = set(meta["gold_msgs"])
            gold = {c for c in ids if gold_msgs & set(chunks[str(c)]["msgs"])}
            gold_sess = {s: {c for c in ids if s in sess[c]} for s in meta["gold_sessions"]}
            gold_sess = {s: v for s, v in gold_sess.items() if v}
            if not gold:  # fall back to session-level gold for seeding
                gold = set().union(set(), *gold_sess.values())

            expression = view.match_query(meta["query"])
            full = view.retrieve(expression, set(), 100000)
            rows_by_id = {h["id"]: h for h in full}
            bm25 = [h["id"] for h in full]
            dense = [ids[i] for i in np.argsort(-(E @ qv))]
            hyb = rrf(bm25[:500], dense[:500])
            # rows for seeds that BM25 does not match at all (dense-only pool members)
            missing = [c for c in hyb[:CANDIDATE_K] if c not in rows_by_id]
            if missing:
                for r in view._rows(missing):
                    rows_by_id[r["id"]] = r

            res = {}
            pool = bm25[:CANDIDATE_K]
            res["sag"] = pool + sag_expand(view, meta["query"], expression, pool, gold, rows_by_id, EXP_K)
            pool = hyb[:CANDIDATE_K]
            lex = sag_expand(view, meta["query"], expression, pool, gold, rows_by_id, EXP_K)
            den = dense_expand(qv, E, ids, pool, gold, EXP_K, set(pool))
            res["hyb_sag"] = pool + lex
            res["hyb_dense"] = pool + den
            res["hyb_mix"] = pool + interleave(lex, den, EXP_K)
            dpool, counts = take(hyb, CANDIDATE_K, sess=sess, cap=SESS_CAP)
            lex_d = sag_expand(view, meta["query"], expression, dpool, gold, rows_by_id, 2 * EXP_K)
            den_d = dense_expand(qv, E, ids, dpool, gold, 2 * EXP_K, set(dpool))
            dexp, _ = take(interleave(lex_d, den_d, 4 * EXP_K), EXP_K, excluded=set(dpool), sess=sess,
                           cap=SESS_CAP, counts=counts)
            res["hyb_mix_div"] = dpool + dexp
            for name, ranking in (("bm25", bm25), ("dense", dense), ("rrf", hyb)):
                res[f"{name}_100"] = ranking[:100]
                res[f"{name}_20"] = ranking[:20]
            # Free stand-ins for the JEV top-20 pick: the same simple selector applied to every 100-candidate set.
            # (A perfect selector would keep all reached gold, since no question has more than 20 gold chunks.)
            dense_pos = {c: i for i, c in enumerate(dense)}
            rrf_pos = {c: i for i, c in enumerate(hyb)}
            for name in ("sag", "hyb_sag", "hyb_dense", "hyb_mix", "dense_100", "rrf_100", "bm25_100"):
                cand = res[name]
                res[f"{name}>dense20"] = sorted(cand, key=lambda c: dense_pos[c])[:20]
                res[f"{name}>rrf20"] = sorted(cand, key=lambda c: rrf_pos.get(c, 10 ** 6))[:20]

            row = {"qid": qid, "type": meta["type"], "corpus_chunks": len(ids), "gold_chunks": len(gold),
                   "gold_sessions": len(gold_sess), "turn_gold": bool(gold_msgs),
                   "gold_rank_bm25": sorted(bm25.index(c) + 1 if c in bm25 else 10 ** 6 for c in gold),
                   "gold_rank_dense": sorted(dense.index(c) + 1 for c in gold),
                   "v": {name: score(r, gold, gold_sess) for name, r in res.items()},
                   "n_cand": {name: len(r) for name, r in res.items()},
                   "cand": {name: r for name, r in res.items() if ">" not in name and not name.endswith("_20")},
                   "gold": sorted(gold)}
            out.write(json.dumps(row) + "\n")
            out.flush()
            del view
            n += 1
            print(f"{n} {qid} chunks={len(ids)} elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"finished: {n} questions written, {skipped} skipped (embeddings not ready)", flush=True)


if __name__ == "__main__":
    main()
