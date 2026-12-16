"""Build chain (bridge-entity) multi-hop questions from LoCoMo conversations.

A chain question identifies an entity through one fact (hop 1, session i) WITHOUT naming it, and asks for
a different fact about that entity stated in another session (hop 2, session j != i). Example shape:
"What did the puppy Audrey adopted in spring chew up?" -> hop 1 says the puppy is Toby, hop 2 says Toby
chewed her shoes. Nothing in this pipeline is LoCoMo-specific: the LLM extracts, links and writes;
generic automatic checks decide what is kept.

Stages (each cached as JSON in OUT, reruns are free):
  A extract   gpt-4o-mini, per session: entities other than the two speakers, their aliases, facts + dia_ids
  B link      union of entities whose lowercased name/alias sets overlap within one conversation;
              bridge candidates = entities with facts in >= 2 sessions
  C generate  gpt-4o-mini, per bridge: up to 2 questions with hop1/hop2 dia_ids
  D verify    keep a question only if ALL hold:
                1 the entity's name/aliases do not appear in the question (whole word, case-insensitive)
                2 hop1 and hop2 ids exist, are disjoint and come from different sessions
                3 reader given hop1+hop2 turns only  -> judged CORRECT  (answerable from gold)
                4 reader given hop1 turns only       -> judged WRONG    (hop 2 is really needed)
                5 reader given the whole conversation -> judged CORRECT (unambiguous in context)
              Reader = gpt-4o-mini, judge = Mem0 ACCURACY_PROMPT with gpt-4o-mini (same as the experiments).
  E ranks     free: BM25 rank of the hop1 / hop2 chunks for the question in SAG's own clean index

Usage: python scripts/build_chain_questions.py OUT_DIR conv-26,conv-30   (or "all")
"""
import asyncio
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / "upstream" / "SAG-Mem-Benchmark"
sys.path.insert(0, str(UP))
from src.harness.mem0_judge import ACCURACY_PROMPT  # noqa: E402

MODEL = "gpt-4o-mini"
PRICE_IN, PRICE_OUT = 0.15e-6, 0.60e-6

EXTRACT = """Below is one session of a chat between {a} and {b} (date: {date}). Each message has an id.

List the specific entities mentioned in this session OTHER THAN {a} and {b} themselves: people (friends, family,
coworkers), pets, places, organizations, named or clearly identifiable objects, creative works, and events.
For each entity give its most specific name (a proper name if one is used, otherwise a short unique description
like "Audrey's new puppy"), other names/descriptions used for it in THIS session, and every fact this session
states about it, each with the ids of the messages that state it. Skip vague mentions with no fact.

Session:
{text}

Return only JSON: {{"entities": [{{"name": "...", "aliases": ["..."], "type": "person|pet|place|org|object|work|event",
"facts": [{{"fact": "...", "ids": ["D1:3"]}}]}}]}}"""

GENERATE = """Two people, {a} and {b}, chatted over many sessions. Below are facts about ONE entity, "{name}"
(also called: {aliases}), gathered from different sessions, with the original messages.

{facts}

Write up to 2 "chain" questions. Each question must:
- identify the entity ONLY through a fact from one session (hop 1), never by its name or any alias listed above;
- ask for a DIFFERENT fact about the entity that is stated in a DIFFERENT session (hop 2);
- have a short answer (a few words) that is stated in the hop-2 messages and NOT in the hop-1 messages;
- read like a natural question one person could ask about the chat (e.g. "What is the name of the dog {a} adopted
  from the shelter?" is NOT a chain question if the answer is in the same session).
If no valid chain question exists, return an empty list.

Return only JSON: {{"questions": [{{"question": "...", "answer": "...", "hop1_ids": ["..."], "hop2_ids": ["..."]}}]}}"""

READER = """Answer the question using only the conversation excerpts below. Give a short answer (a few words).
If the excerpts do not contain the answer, reply exactly "No information available".

Excerpts:
{context}

Question: {question}
Answer:"""


def env():
    values = {}
    for line in (UP / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            values[k.strip()] = v.strip().strip("'\"")
    return values


class LLM:
    def __init__(self):
        e = env()
        self.client = AsyncOpenAI(api_key=e.get("JUDGE_LLM_API_KEY") or e["OPENAI_API_KEY"],
                                  base_url=e["OPENAI_BASE_URL"])
        self.sem = asyncio.Semaphore(10)
        self.usage = defaultdict(lambda: [0, 0])

    async def __call__(self, role, prompt, json_mode=True):
        async with self.sem:
            for attempt in range(4):
                try:
                    kw = {"response_format": {"type": "json_object"}} if json_mode else {}
                    r = await self.client.chat.completions.create(
                        model=MODEL, temperature=0, messages=[{"role": "user", "content": prompt}], **kw)
                    self.usage[role][0] += r.usage.prompt_tokens
                    self.usage[role][1] += r.usage.completion_tokens
                    text = r.choices[0].message.content
                    return json.loads(text) if json_mode else text.strip()
                except Exception as exc:  # network / JSON errors: retry, then give up on this item
                    if attempt == 3:
                        print(f"  [{role}] failed: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
                        return None
                    await asyncio.sleep(2 * (attempt + 1))

    def cost(self):
        return {role: round(i * PRICE_IN + o * PRICE_OUT, 4) for role, (i, o) in self.usage.items()}


def sessions(sample):
    c = sample["conversation"]
    keys = sorted((k for k in c if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1]))
    return [(k, c[k], c.get(k + "_date_time", "")) for k in keys]


def turn_index(sample):
    out = {}
    for key, turns, date in sessions(sample):
        for t in turns:
            out[t["dia_id"]] = {**t, "session": key, "date": date}
    return out


def render(turns):
    return "\n".join(f"[{t['dia_id']}] ({t['date']}) {t['speaker']}: {t['text']}" for t in turns)


def cached(path, compute):
    if path.exists():
        return json.loads(path.read_text())
    value = compute()
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    return value


async def extract(llm, sample):
    c = sample["conversation"]
    async def one(key, turns, date):
        text = "\n".join(f"[{t['dia_id']}] {t['speaker']}: {t['text']}" for t in turns)
        r = await llm("extract", EXTRACT.format(a=c["speaker_a"], b=c["speaker_b"], date=date, text=text))
        return {"session": key, "entities": (r or {}).get("entities", [])}
    return await asyncio.gather(*(one(*s) for s in sessions(sample)))


def link(extracted, turns):
    """Union-find over (session, entity) records whose lowercased name/alias sets intersect."""
    records = []
    for sess in extracted:
        for ent in sess["entities"]:
            names = {n.strip().lower() for n in [ent.get("name", "")] + list(ent.get("aliases") or []) if n and n.strip()}
            facts = [f for f in ent.get("facts", []) if f.get("ids") and all(i in turns for i in f["ids"])]
            if names and facts:
                records.append({"session": sess["session"], "names": names, "name": ent["name"], "facts": facts})
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    by_name = defaultdict(list)
    for i, r in enumerate(records):
        for n in r["names"]:
            by_name[n].append(i)
    for ids in by_name.values():
        for j in ids[1:]:
            parent[find(j)] = find(ids[0])
    groups = defaultdict(list)
    for i in range(len(records)):
        groups[find(i)].append(records[i])
    bridges = []
    for members in groups.values():
        if len({m["session"] for m in members}) < 2:
            continue
        names = sorted(set().union(*(m["names"] for m in members)))
        proper = [m["name"] for m in members if m["name"][:1].isupper()]
        bridges.append({"name": proper[0] if proper else members[0]["name"], "aliases": names,
                        "facts": [{"session": m["session"], **f} for m in members for f in m["facts"]]})
    return bridges


async def generate(llm, sample, bridges, turns):
    c = sample["conversation"]
    async def one(b):
        facts = "\n".join(f"- ({f['session']}) {f['fact']}\n" + "\n".join(
            f"    [{i}] {turns[i]['speaker']}: {turns[i]['text']}" for i in f["ids"]) for f in b["facts"])
        r = await llm("generate", GENERATE.format(a=c["speaker_a"], b=c["speaker_b"], name=b["name"],
                                                  aliases=", ".join(b["aliases"]), facts=facts))
        return [{**q, "entity": b["name"], "aliases": b["aliases"]} for q in (r or {}).get("questions", [])]
    return [q for qs in await asyncio.gather(*(one(b) for b in bridges)) for q in qs]


async def answer_and_judge(llm, question, gold, context):
    hyp = await llm("verify_reader", READER.format(context=context, question=question), json_mode=False)
    if hyp is None:
        return None, None
    j = await llm("verify_judge", ACCURACY_PROMPT.format(question=question, gold_answer=gold, generated_answer=hyp))
    return hyp, (str((j or {}).get("label", "")).upper() == "CORRECT") if j else None


async def verify(llm, sample, candidates, turns):
    full = render(list(turns.values()))
    async def one(q):
        checks = {}
        h1, h2 = [i for i in q.get("hop1_ids", []) if i in turns], [i for i in q.get("hop2_ids", []) if i in turns]
        text = q.get("question", "")
        checks["no_leak"] = not any(re.search(rf"\b{re.escape(n)}\b", text, re.I) for n in q["aliases"])
        checks["hops_valid"] = (bool(h1) and bool(h2) and len(h1) == len(q["hop1_ids"]) and len(h2) == len(q["hop2_ids"])
                                and not set(h1) & set(h2)
                                and not {turns[i]["session"] for i in h1} & {turns[i]["session"] for i in h2})
        if not (checks["no_leak"] and checks["hops_valid"]):
            return {**q, "checks": checks, "keep": False}
        gold_ctx = render([turns[i] for i in sorted(set(h1 + h2), key=list(turns).index)])
        hyp_g, ok_g = await answer_and_judge(llm, text, q["answer"], gold_ctx)
        checks["gold_correct"] = ok_g is True
        if checks["gold_correct"]:
            hyp_1, ok_1 = await answer_and_judge(llm, text, q["answer"], render([turns[i] for i in h1]))
            checks["hop1_alone_wrong"] = ok_1 is False
            if checks["hop1_alone_wrong"]:
                hyp_f, ok_f = await answer_and_judge(llm, text, q["answer"], full)
                checks["full_context_correct"] = ok_f is True
                q["full_context_answer"] = hyp_f
        return {**q, "checks": checks, "keep": all(checks.values()) and len(checks) == 5}
    return await asyncio.gather(*(one(q) for q in candidates))


def bm25_ranks(sample, kept):
    """Free: rank of the hop1/hop2 chunks for each question in SAG's own clean BM25 index."""
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    from noise_stage0 import build
    with tempfile.TemporaryDirectory(dir="/dev/shm") as wd:
        view, by_msg, size = build(sample, wd)
        for q in kept:
            ranking = [h["id"] for h in view.retrieve(view.match_query(q["question"]), set(), 100000)]
            pos = {cid: i + 1 for i, cid in enumerate(ranking)}
            best = lambda ids: min((pos.get(c, 10 ** 6) for i in ids for c in by_msg.get(i, ())), default=10 ** 6)
            q["rank_hop1"], q["rank_hop2"], q["corpus_chunks"] = best(q["hop1_ids"]), best(q["hop2_ids"]), size
    return kept


async def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    data = json.load(open(ROOT / "data/locomo10.json"))
    wanted = None if sys.argv[2] == "all" else set(sys.argv[2].split(","))
    llm = LLM()
    report = {}
    for sample in data:
        sid = sample["sample_id"]
        if wanted and sid not in wanted:
            continue
        turns = turn_index(sample)
        p = lambda stage: out / f"{sid}.{stage}.json"
        ex = p("A_extract")
        extracted = json.loads(ex.read_text()) if ex.exists() else await extract(llm, sample)
        ex.write_text(json.dumps(extracted, ensure_ascii=False, indent=1))
        bridges = cached(p("B_bridges"), lambda: link(extracted, turns))
        gp = p("C_candidates")
        cands = json.loads(gp.read_text()) if gp.exists() else await generate(llm, sample, bridges, turns)
        gp.write_text(json.dumps(cands, ensure_ascii=False, indent=1))
        vp = p("D_verified")
        verified = json.loads(vp.read_text()) if vp.exists() else await verify(llm, sample, cands, turns)
        vp.write_text(json.dumps(verified, ensure_ascii=False, indent=1))
        kept = bm25_ranks(sample, [q for q in verified if q["keep"]])
        p("E_kept").write_text(json.dumps(kept, ensure_ascii=False, indent=1))
        fails = defaultdict(int)
        for q in verified:
            for k, v in q["checks"].items():
                if not v:
                    fails[k] += 1
                    break
        report[sid] = {"sessions": len(extracted), "entities": sum(len(s["entities"]) for s in extracted),
                       "bridges": len(bridges), "candidates": len(cands), "kept": len(kept), "first_failure": dict(fails)}
        print(sid, report[sid], flush=True)
    report["cost_usd"] = llm.cost()
    report["cost_total_usd"] = round(sum(llm.cost().values()), 4)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["cost_usd"]), "total", report["cost_total_usd"])


if __name__ == "__main__":
    asyncio.run(main())
