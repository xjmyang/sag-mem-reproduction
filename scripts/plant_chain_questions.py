"""Plant bridge-entity chains into LoCoMo conversations and write chain + direct questions (option A).

For each conversation we plan K items. An item is a NEW fictional entity (person, pet, place, object, group)
owned by one speaker, with two facts stated by that speaker in two sessions at least 3 sessions apart:
  hop 1 (session i): introduces the entity by name with an identifying description
  hop 2 (session j): mentions the entity BY NAME ONLY with a new fact (the answer); it must not repeat the
                     hop-1 description, so the only link between hop 2 and the chain question is the name.
Questions:
  chain  : identifies the entity through the hop-1 description, never by name -> needs hop 1 to reach hop 2
  direct : the same question but naming the entity -> control; same hop-2 evidence, one hop
Each planted message is written by gpt-4o-mini in the speaker's voice, given the surrounding turns, and is
inserted right after a random turn of the owning speaker.

Automatic checks (all must hold; reader = gpt-4o-mini, judge = Mem0 ACCURACY_PROMPT, as in the experiments):
  1 entity name is new: not present (whole word, case-insensitive) in any of the 10 original conversations
  2 the chain question does not contain the name; the direct question does
  3 hop-2 message contains the name and shares no content word (len >= 4) with the hop-1 description
  4 reader given hop1+hop2 planted messages answers the chain question correctly
  5 reader given hop1 alone fails the chain question
  6 reader given the whole planted conversation answers the chain question correctly
Items failing any check are dropped and NOT planted in the final dataset.
Free extra: BM25 rank (SAG's own clean index) of the hop-1 and hop-2 chunks for both questions.

Outputs: data/chain/planted/{items.json, report.json}, data/chain/locomo10_planted.json,
         data/questions/chain_planted.json (chain qids), data/questions/chain_direct.json (direct qids)

Usage: python scripts/plant_chain_questions.py K conv-26,conv-30|all [--out DIR]
"""
import asyncio
import json
import random
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_chain_questions import LLM, answer_and_judge, sessions  # noqa: E402

TYPES = ["coworker", "neighbor", "relative", "old friend", "pet", "restaurant or cafe", "shop", "club or group",
         "vehicle", "musical instrument or gadget", "teacher or coach", "doctor or therapist"]
FACTS = ["a favorite food or drink", "where it is located or lives", "a gift it gave or received", "its age or how old it is",
         "where it came from", "its color or look", "a skill or talent", "when it meets or opens (day/time)",
         "a prize or achievement", "a problem or injury it had", "its job or purpose", "a habit or quirk"]
GAP = 3
STOP = set("that this with have from they them their there what when where which about would could should been "
           "into your just really also some like very will more than then were".split())

WRITE = """Two friends, {a} and {b}, chat in sessions. We will add two short messages from {owner} about a NEW
{etype} in {owner}'s life (fictional, invent it). Its name is "{name}" (use exactly this name).

Session A ({date_a}), turns around where message 1 goes:
{ctx_a}

Session B ({date_b}), turns around where message 2 goes:
{ctx_b}

Write:
- "name": "{name}".
- "description": the identifying description used in message 1, e.g. "the neighbor who repairs old radios".
- "message1": {owner}'s message in session A that introduces the entity BY NAME together with that description.
  Natural, casual, 1-2 sentences, fits the flow; no dates or relative times.
- "fact": a new, specific, concrete fact about the entity with a short answer (2-4 words). Prefer this kind of fact:
  {fact_kind} (pick another kind only if it does not fit). Avoid generic answers.
- "message2": {owner}'s message in session B that mentions the entity BY NAME ONLY and states the fact. It must NOT
  repeat or paraphrase the description or any of its words. 1-2 sentences, casual, fits the flow; no dates.
- "chain_question": a third-person question about the fact that refers to the entity ONLY through the description
  (never the name) and names {owner} (never "I"/"my"), e.g. "What does {owner}'s neighbor who repairs old radios grow
  in her garden?"
- "direct_question": the same question but naming the entity instead of describing it, e.g. "What does {owner}'s
  neighbor Rosa grow in her garden?" -> must contain the name.
- "answer": the short answer (2-4 words).

Return only JSON with keys name, description, message1, fact, message2, chain_question, direct_question, answer."""


def all_text():
    data = json.load(open(ROOT / "data/locomo10.json"))
    return "\n".join(str(t.get("text") or "") for s in data for _, turns, _ in sessions(s) for t in turns)


def plan(sample, k, rng):
    sess = sessions(sample)
    a, b = sample["conversation"]["speaker_a"], sample["conversation"]["speaker_b"]
    items = []
    for n in range(k):
        i = rng.randrange(0, len(sess) - GAP)
        j = rng.randrange(i + GAP, len(sess))
        owner = (a, b)[n % 2]
        def slot(s_index):
            turns = sess[s_index][1]
            own = [p for p, t in enumerate(turns) if t["speaker"] == owner] or [len(turns) - 1]
            return rng.choice(own)
        items.append({"item": f"{sample['sample_id']}#P{n}", "owner": owner, "etype": TYPES[(n + rng.randrange(len(TYPES))) % len(TYPES)],
                      "fact_kind": FACTS[rng.randrange(len(FACTS))],
                      "s1": sess[i][0], "pos1": slot(i), "s2": sess[j][0], "pos2": slot(j)})
    return items


def ctx(turns, pos):
    lo, hi = max(0, pos - 3), min(len(turns), pos + 3)
    return "\n".join(f"{t['speaker']}: {t['text']}" for t in turns[lo:hi])


def plant(sample, items):
    """Return a deep copy of sample with the items' messages inserted (later positions first, per session)."""
    out = json.loads(json.dumps(sample))
    c = out["conversation"]
    inserts = []
    for it in items:
        inserts.append((it["s1"], it["pos1"], {"speaker": it["owner"], "dia_id": f"{it['item'].split('#')[1]}a:{it['s1']}",
                                               "text": it["message1"]}))
        inserts.append((it["s2"], it["pos2"], {"speaker": it["owner"], "dia_id": f"{it['item'].split('#')[1]}b:{it['s2']}",
                                               "text": it["message2"]}))
    for s, pos, turn in sorted(inserts, key=lambda x: (x[0], -x[1])):
        c[s].insert(pos + 1, turn)
    for it in items:
        it["hop1_id"] = f"{it['item'].split('#')[1]}a:{it['s1']}"
        it["hop2_id"] = f"{it['item'].split('#')[1]}b:{it['s2']}"
    return out


def words(text):
    return {w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in STOP}


NAMES = """List 60 distinct, uncommon given names from many cultures that start with one of the letters {letters}
(e.g. Ottoline, Bram, Ifeoma, Teodor), one word each, no common English names. Return only JSON: {{"names": ["..."]}}"""


async def name_pool(llm, corpus_text, out):
    """Uncommon names that never occur in the original corpus, generated once and cached."""
    path = ROOT / "data/chain/name_pool.json"
    if path.exists():
        return json.loads(path.read_text())
    names = []
    for letters in ("A B C D", "E F G H", "I J K L", "M N O P", "Q R S T", "U V W Y Z"):
        r = await llm("names", NAMES.format(letters=letters))
        names += [n.strip() for n in (r or {}).get("names", []) if re.fullmatch(r"[A-Z][a-z]{2,}", n.strip())]
    names = sorted({n for n in names if not re.search(rf"\b{n}\b", corpus_text, re.I)})
    random.Random(7).shuffle(names)
    path.write_text(json.dumps(names, indent=0))
    return names


async def write_items(llm, sample, items):
    c = sample["conversation"]
    dates = {k: d for k, _, d in sessions(sample)}
    turns = {k: t for k, t, _ in sessions(sample)}
    async def one(it):
        r = await llm("write", WRITE.format(a=c["speaker_a"], b=c["speaker_b"], owner=it["owner"], etype=it["etype"],
                                            name=it["name"], fact_kind=it["fact_kind"],
                                            date_a=dates[it["s1"]], ctx_a=ctx(turns[it["s1"]], it["pos1"]),
                                            date_b=dates[it["s2"]], ctx_b=ctx(turns[it["s2"]], it["pos2"])))
        return {**it, **(r or {}), "name": it["name"]}
    return await asyncio.gather(*(one(it) for it in items))


async def verify(llm, sample, items, corpus_text):
    from build_chain_questions import render, turn_index
    planted = plant(sample, [it for it in items if all(it.get(k) for k in ("name", "message1", "message2"))])
    turns = turn_index(planted)
    full = render(list(turns.values()))
    async def one(it):
        ch = {}
        name = str(it.get("name") or "")
        has = lambda text: bool(name) and re.search(rf"\b{re.escape(name)}\b", text or "", re.I) is not None
        ch["name_new"] = bool(name) and not has(corpus_text)
        ch["questions_ok"] = not has(it.get("chain_question")) and has(it.get("direct_question"))
        ch["hop2_isolated"] = (has(it.get("message2")) and has(it.get("message1"))
                               and not (words(it.get("description", "")) & words(it.get("message2", ""))))
        if all(ch.values()):
            h1, h2 = turns[it["hop1_id"]], turns[it["hop2_id"]]
            _, ok = await answer_and_judge(llm, it["chain_question"], it["answer"], render([h1, h2]))
            ch["gold_correct"] = ok is True
            if ok:
                _, ok1 = await answer_and_judge(llm, it["chain_question"], it["answer"], render([h1]))
                ch["hop1_alone_wrong"] = ok1 is False
                if ok1 is False:
                    hyp, okf = await answer_and_judge(llm, it["chain_question"], it["answer"], full)
                    ch["full_context_correct"] = okf is True
                    it["full_context_answer"] = hyp
        return {**it, "checks": ch, "keep": len(ch) == 6 and all(ch.values())}  # 7-8 added by quality()
    return await asyncio.gather(*(one(it) for it in items))


QUALITY = """Check a synthetic question strictly. Two chat messages were written by {owner}:
message 1: {m1}
message 2: {m2}
chain question: {q}
direct question: {qd}
answer: {a}

Answer each with true/false:
- "sensible": the chain question makes sense for this kind of entity (e.g. an instrument does not drink tea) and
  reads naturally.
- "description_matches": every detail the chain question uses to describe the entity is stated in message 1, and it
  attributes the entity to the right person.
- "answer_in_message2": message 2 states the answer to the chain question (not just something on a similar topic).
- "same_question": the direct question asks the same thing as the chain question, only naming the entity.
Return only JSON: {{"sensible": bool, "description_matches": bool, "answer_in_message2": bool,
"same_question": bool, "issue": "<10 words"}}"""


def answer_words_in(answer, message):
    stems = lambda t: {w[:4] for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in STOP | {"the", "and"}}
    return stems(answer) <= stems(message)


async def quality(llm, items):
    """Stricter checks 7-8 for items that passed 1-6 (the Mem0 judge is lenient by design)."""
    async def one(it):
        if not it["keep"] or "quality" in it:
            return it
        r = await llm("quality", QUALITY.format(owner=it["owner"], m1=it["message1"], m2=it["message2"],
                                                q=it["chain_question"], qd=it["direct_question"], a=it["answer"]))
        it["quality"] = r or {}
        it["checks"]["answer_words_in_hop2"] = answer_words_in(it["answer"], it["message2"])
        it["checks"]["quality_review"] = all(it["quality"].get(k) is True for k in
                                             ("sensible", "description_matches", "answer_in_message2", "same_question"))
        it["keep"] = all(it["checks"].values())
        return it
    return await asyncio.gather(*(one(it) for it in items))


def bm25(sample, kept):
    from noise_stage0 import build
    with tempfile.TemporaryDirectory(dir="/dev/shm") as wd:
        view, by_msg, size = build(sample, wd)
        for it in kept:
            for key in ("chain", "direct"):
                ranking = [h["id"] for h in view.retrieve(view.match_query(it[f"{key}_question"]), set(), 100000)]
                pos = {cid: n + 1 for n, cid in enumerate(ranking)}
                for hop in ("hop1", "hop2"):
                    it[f"rank_{key}_{hop}"] = min((pos.get(c, 10 ** 6) for c in by_msg.get(it[f"{hop}_id"], ())),
                                                  default=10 ** 6)
            it["corpus_chunks"] = size


async def main():
    k, which = int(sys.argv[1]), sys.argv[2]
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else ROOT / "data/chain/planted"
    out.mkdir(parents=True, exist_ok=True)
    final = "--out" not in sys.argv
    data = json.load(open(ROOT / "data/locomo10.json"))
    corpus_text = all_text()
    llm = LLM()
    rng = random.Random(20261215)
    pool = await name_pool(llm, corpus_text, out)
    report, all_items, planted_data, chain_ids, direct_ids = {}, [], [], [], []
    for sample in data:
        sid = sample["sample_id"]
        items = plan(sample, k, rng)  # always consume rng so a subset run plans the same items
        for it in items:  # names assigned in fixed order across all conversations: unique and corpus-new
            it["name"] = pool.pop(0)
        if which != "all" and sid not in which.split(","):
            planted_data.append(sample)
            continue
        cache = out / f"{sid}.items.json"
        if cache.exists():
            items = json.loads(cache.read_text())
        else:
            items = await verify(llm, sample, await write_items(llm, sample, items), corpus_text)
            cache.write_text(json.dumps(items, ensure_ascii=False, indent=1))
        items = await quality(llm, items)
        cache.write_text(json.dumps(items, ensure_ascii=False, indent=1))
        kept = [it for it in items if it["keep"]]
        new = plant(sample, kept)
        bm25(new, kept)
        base = len(new["qa"])
        for n, it in enumerate(kept):
            for key, ids in (("chain", chain_ids), ("direct", direct_ids)):
                ids.append(f"{sid}:{len(new['qa'])}")
                it[f"{key}_qid"] = ids[-1]
                new["qa"].append({"question": it[f"{key}_question"], "answer": it["answer"],
                                  "evidence": [it["hop1_id"], it["hop2_id"]] if key == "chain" else [it["hop2_id"]],
                                  "category": 1})
        assert new["qa"][:base] == sample["qa"]
        planted_data.append(new)
        all_items.extend(kept)
        fails = {}
        for it in items:
            first = next((c for c, v in it["checks"].items() if not v), None)
            if first:
                fails[first] = fails.get(first, 0) + 1
        report[sid] = {"planned": len(items), "kept": len(kept), "first_failure": fails}
        print(sid, report[sid], flush=True)
    report["cost_usd"] = llm.cost()
    report["cost_total_usd"] = round(sum(llm.cost().values()), 4)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "kept_items.json").write_text(json.dumps(all_items, ensure_ascii=False, indent=1))
    print("cost", report["cost_usd"], "total", report["cost_total_usd"])
    if final:
        (ROOT / "data/chain/locomo10_planted.json").write_text(json.dumps(planted_data, ensure_ascii=False))
        (ROOT / "data/questions/chain_planted.json").write_text(json.dumps(chain_ids, indent=0))
        (ROOT / "data/questions/chain_direct.json").write_text(json.dumps(direct_ids, indent=0))


if __name__ == "__main__":
    asyncio.run(main())
