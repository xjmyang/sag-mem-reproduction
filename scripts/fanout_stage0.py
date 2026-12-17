"""E1 bridge fan-out, free stage (no model calls). Design: docs/BRIDGE_STRESS_DESIGN.md section 2.

For each of the 46 planted chain items (globally unique bridge name, hop 1 easy to retrieve), build a private copy of
its planted conversation with k extra turns that mention the bridge name but share no content word with the item's
questions / description / answer (k = 0, 5, 20, 50, 100; nested; one inserted turn per chunk, verified after chunking).
Control: the same k turns with the name replaced by k distinct fresh pseudo-names (same corpus size, bridge df stays 2).

Distractor texts reuse the 340 generated messages of the 170 planned items (their own name swapped for the target's
name). Index with SAG-Mem's own chunker + SAG2 SQLite BM25 and measure, with an ORACLE judge (gold chunks found in the
first round as seeds at 1.0, padded to 10 with top BM25 chunks at 0.1, as in noise stage 0):

  hop1_pool / hop2_pool0   hop-1 / hop-2 chunk in the first-round BM25 pool (top 50)
  name_term, name_term_rank, name_df   bridge name among the 20 expansion terms SAG derives from the seeds
  hop2_exp                 hop-2 chunk in the 50 expansion candidates
  hop2_name_rank           rank of hop 2 among chunks containing the name under SAG's expansion ranking expression
                           (name forced into the term list if SAG dropped it); 1-2 is roughly what survives the
                           round-robin over 20 term lists into 50 slots
  hop2_reach               hop 2 in first round or expansion = upper bound of what the judge can select
  distractors_exp          inserted distractor chunks among the expansion candidates

Gate: at k=0 the first-round pool and the expansion pool seeded with the real run's JEV frontier must reproduce the
saved trace of results/chain/n0 for every chain and direct question.

Usage: [FANOUT_BASE=n0|n9] python scripts/fanout_stage0.py [levels, default 0,5,20,50,100]
  FANOUT_BASE=n9 runs the same construction on the +9-noise planted corpus (~10x larger) to separate
  the relative (df/N, idf) from the absolute (same-name chunks competing for expansion slots) effect of fan-out.
"""
import copy
import json
import random
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from noise_stage0 import build, CANDIDATE_K, SEED_K, TERM_LIMIT  # noqa: E402
from zleap.sag2._algorithm import quote_term, tokenize  # noqa: E402

PLANT_GAP = 3  # slots this close to a planted hop-1/hop-2 turn are skipped
INS_GAP = 2  # >= 2 original turns between two inserted turns, so no 3-message chunk holds two of them
STOP = set("that this with have from they them their there what when where which about would could should been "
           "into your just really also some like very will more than then were does".split())
BASE = __import__("os").environ.get("FANOUT_BASE", "n0")  # n0 = clean planted corpus; n9 = planted + 9 distractor conversations
BASE_DATA = {"n0": ROOT / "data/chain/locomo10_planted.json", "n9": ROOT / "data/noise/planted_n9.json"}[BASE]
PLANTED = {s["sample_id"]: s for s in json.load(open(BASE_DATA))}
ITEMS = json.load(open(ROOT / "data/chain/planted/kept_items.json"))
ITEMS = ITEMS[:int(__import__("os").environ.get("FANOUT_LIMIT", len(ITEMS)))]


def load_run(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("status") == "succeeded":
            rows[r["question_id"]] = r
    return rows


RUN0 = load_run(ROOT / f"results/chain/{BASE}/run.jsonl")


def stems(text, drop=()):
    drop = {d.lower() for d in drop}
    return {w[:4] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in STOP and w not in drop}


def distractor_pool():
    pool = []
    for f in sorted((ROOT / "data/chain").glob("*/conv-*.items.json")):
        for it in json.load(open(f)):
            for k in ("message1", "message2"):
                text = it.get(k) or ""
                if it.get("name") and re.search(rf"\b{re.escape(it['name'])}\b", text):
                    pool.append({"src": it.get("item", f.name) + ":" + k, "src_name": it["name"],
                                 "template": re.sub(rf"\b{re.escape(it['name'])}\b", "{NAME}", text)})
    seen, out = set(), []
    for p in pool:
        if p["template"] not in seen:
            seen.add(p["template"])
            out.append(p)
    return out


POOL = distractor_pool()


def corpus_vocab():
    words = set()
    for s in PLANTED.values():
        for k, v in s["conversation"].items():
            if k.startswith("session_") and isinstance(v, list):
                for t in v:
                    words.update(w.lower() for w in re.findall(r"[A-Za-z]+", str(t.get("text") or "")))
    for p in POOL:
        words.update(w.lower() for w in re.findall(r"[A-Za-z]+", p["template"]))
    return words


VOCAB = corpus_vocab()


def pseudo_names(n, rng):
    cons, vows = "bdfgklmnprstvz", "aeiou"
    out = set()
    while len(out) < n:
        name = "".join(rng.choice(cons) + rng.choice(vows) for _ in range(3)) + rng.choice("nrslx")
        if name not in VOCAB:
            out.add(name.capitalize())
    return sorted(out)


def session_keys(conv):
    return sorted((k for k in conv if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1]))


def plan(it, kmax):
    """Distractor templates + insertion slots for one item (nested: the first k are used at level k)."""
    rng = random.Random(f"fanout:{it['item']}")
    banned = stems(" ".join([it["chain_question"], it["direct_question"], it["description"], it["answer"],
                             it["fact"]]), drop=[it["owner"]])
    cands = [p for p in POOL if p["src_name"] != it["name"]
             and not (stems(p["template"].replace("{NAME}", "")) & banned)]
    rng.shuffle(cands)
    conv = PLANTED[it["item"].split("#")[0]]["conversation"]
    slots = []
    for sk in session_keys(conv):
        turns = conv[sk]
        planted = [i for i, t in enumerate(turns) if t["dia_id"] in (it["hop1_id"], it["hop2_id"])]
        for i in range(len(turns)):  # slot i = insert after turn i
            if all(i - p >= PLANT_GAP or p - i > PLANT_GAP for p in planted):
                slots.append((sk, i))
    rng.shuffle(slots)
    chosen = []
    for sk, i in slots:
        if all(s != sk or abs(i - j) >= INS_GAP for s, j in chosen):
            chosen.append((sk, i))
        if len(chosen) == kmax:
            break
    n = min(kmax, len(cands), len(chosen))
    return cands[:n], chosen[:n], len(cands), len(chosen)


def variant(it, templates, slots, k, names):
    sample = copy.deepcopy(PLANTED[it["item"].split("#")[0]])
    conv = sample["conversation"]
    by_session = defaultdict(list)
    for j in range(k):
        by_session[slots[j][0]].append((slots[j][1], j))
    ids = []
    for sk, ins in by_session.items():
        for i, j in sorted(ins, reverse=True):
            did = f"F{j}:{it['item']}"
            conv[sk].insert(i + 1, {"speaker": it["owner"], "dia_id": did,
                                    "text": templates[j]["template"].replace("{NAME}", names[j])})
            ids.append(did)
    return sample, ids


def oracle_seeds(pool_hits, gold):
    filler = [h for h in pool_hits if h["id"] not in gold]
    return ([{**h, "jev_score": 1.0} for h in pool_hits if h["id"] in gold]
            + [{**h, "jev_score": 0.1} for h in filler])[:SEED_K]


def measure(view, by_msg, it, kind, distractor_ids, gate=False):
    qid = it[f"{kind}_qid"]
    query = RUN0[qid]["query"]["text"]
    name = " ".join(tokenize(it["name"]))
    h1, h2 = by_msg[it["hop1_id"]], by_msg[it["hop2_id"]]
    dchunks = set().union(*[by_msg[d] for d in distractor_ids]) if distractor_ids else set()
    expression = view.match_query(query)
    full = view.retrieve(expression, set(), 100000)
    rank = {h["id"]: i + 1 for i, h in enumerate(full)}
    pool_hits = full[:CANDIDATE_K]
    pool = [h["id"] for h in pool_hits]
    out = {"hop1_rank": min(rank.get(c, 10 ** 6) for c in h1), "hop2_rank": min(rank.get(c, 10 ** 6) for c in h2),
           "hop1_pool": bool(h1 & set(pool)), "hop2_pool0": bool(h2 & set(pool)),
           "distractors_pool0": len(dchunks & set(pool))}
    if gate:
        trace = RUN0[qid]["backend_stats"]["sag2_trace"]
        out["gate_hop0"] = pool == trace[0]["candidate_ids"]
        if len(trace) > 2:
            jev0 = {s["id"]: s["score"] for s in trace[1]["scores"]}
            order = [s["id"] for s in trace[1]["scores"]][:SEED_K]
            by_id = {h["id"]: h for h in pool_hits}
            seeds = [{**by_id[i], "jev_score": jev0[i]} for i in order if i in by_id]
            terms = view.expansion_terms(query, seeds, TERM_LIMIT)
            hits, _ = view.retrieve_expansion(expression, terms, set(pool), CANDIDATE_K)
            out["gate_hop1"] = [h["id"] for h in hits] == trace[2]["candidate_ids"]
    seeds = oracle_seeds(pool_hits, h1 | h2)
    terms = view.expansion_terms(query, seeds, TERM_LIMIT)
    term_names = [t["term"] for t in terms]
    hits, _ = view.retrieve_expansion(expression, terms, set(pool), CANDIDATE_K) if terms else ([], [])
    exp = [h["id"] for h in hits]
    forced = terms if name in term_names else terms + [{"term": name, "kind": "word"}]
    ranking = " OR ".join(quote_term(t["term"]) for t in forced) + f" OR ({expression})"
    name_list = [h["id"] for h in view.retrieve(ranking, set(pool), 100000, term=name)]
    h2_name = [i + 1 for i, c in enumerate(name_list) if c in h2]
    out.update({
        "name_term": name in term_names,
        "name_term_rank": term_names.index(name) + 1 if name in term_names else None,
        "name_df": view.frequency(name),
        "hop2_exp": bool(h2 & set(exp)),
        "hop2_name_rank": h2_name[0] if h2_name else None,
        "name_list_len": len(name_list),
        "hop2_reach": bool(h2 & (set(pool) | set(exp))),
        "distractors_exp": len(dchunks & set(exp)),
    })
    return out


def main():
    levels = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,5,20,50,100").split(",")]
    kmax = max(levels)
    out_dir = ROOT / "results" / ("fanout_stage0" if BASE == "n0" else f"fanout_stage0_{BASE}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, plans = [], {}
    overlap = {}
    with tempfile.TemporaryDirectory(dir="/dev/shm") as wd:
        for n_item, it in enumerate(ITEMS):
            templates, slots, n_cands, n_slots = plan(it, kmax)
            plans[it["item"]] = {"candidates": n_cands, "slots": n_slots, "used": len(templates),
                                 "templates": [t["src"] for t in templates], "slots_used": slots}
            fresh = pseudo_names(kmax, random.Random(f"control:{it['item']}"))
            overlap[it["item"]] = bool(stems(it["message2"], drop=[it["name"], it["owner"]])
                                       & stems(it["chain_question"], drop=[it["owner"]]))
            for k in levels:
                k_eff = min(k, len(templates))
                for cond in (("fanout", "control") if k > 0 else ("fanout",)):
                    names = [it["name"]] * k_eff if cond == "fanout" else fresh[:k_eff]
                    sample, dids = variant(it, templates, slots, k_eff, names)
                    sub = Path(wd) / f"{n_item}_{k}_{cond}"
                    sub.mkdir()
                    view, by_msg, size = build(sample, sub)
                    dchunks = [by_msg[d] for d in dids]
                    flat = set().union(*dchunks) if dchunks else set()
                    check = {"distractor_chunks": len(flat),
                             "touch_hops": bool(flat & (by_msg[it["hop1_id"]] | by_msg[it["hop2_id"]]))}
                    for kind in ("chain", "direct"):
                        m = measure(view, by_msg, it, kind, dids, gate=(k == 0))
                        rows.append({"item": it["item"], "name": it["name"], "kind": kind, "k": k, "k_eff": k_eff,
                                     "cond": cond, "corpus_chunks": size, "hop2_q_overlap": overlap[it["item"]],
                                     **check, **m})
                    del view
                    shutil.rmtree(sub)
            print(f"{n_item + 1}/{len(ITEMS)} {it['item']} {it['name']}: candidates {plans[it['item']]['candidates']}, "
                  f"slots {plans[it['item']]['slots']}", flush=True)
    (out_dir / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (out_dir / "plans.json").write_text(json.dumps(plans, indent=1))
    print("done", len(rows))


if __name__ == "__main__":
    main()
