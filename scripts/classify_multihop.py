"""Label LoCoMo multi-hop (category 1) questions by reasoning structure, for the noise experiment.

Types:
  aggregation - collect/count/list several facts about the SAME subject named in the question;
                every evidence message can be found from the question's own words/subject.
  comparison  - facts about two or more subjects named in the question (e.g. "both", "in common").
  chain       - at least one evidence message can only be identified through an intermediate
                entity/fact stated in ANOTHER evidence message (a bridge the question does not name).
For chain questions the model also lists which evidence dia_ids are bridge-dependent.

Usage: python scripts/classify_multihop.py   (gpt-4o-mini via upstream .env, ~$0.03)
Output: data/questions/multi_hop_types.json
"""
import asyncio
import json
import os
from pathlib import Path

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
PROMPT = """You are labeling the reasoning structure of a question about a long chat between two people.
You get the question, its gold answer, and the gold evidence messages (with ids).

Choose exactly one type:
- "aggregation": the answer collects, counts or lists several facts about the SAME subject that the question names
  (e.g. "What activities has X done?"). Each evidence message is about the question's subject/topic and could be
  found by searching for the question's own words.
- "comparison": the question names two or more subjects and combines facts about each (e.g. "What do X and Y both like?").
- "chain": at least one evidence message can only be identified after reading another evidence message, because it is
  about an intermediate entity/fact that the question does not name (e.g. "What breed is the dog X adopted from the
  shelter where she volunteers?" needs the shelter's name first).

For "chain", list in "bridge_dependent" the ids of the evidence messages that are only reachable through another
evidence message. Otherwise give an empty list.

Question: {question}
Gold answer: {answer}
Evidence messages:
{evidence}

Return only JSON: {{"type": "aggregation|comparison|chain", "bridge_dependent": [ids], "reason": "<15 words"}}"""


def env():
    values = {}
    for line in (ROOT / "upstream/SAG-Mem-Benchmark/.env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            values[k.strip()] = v.strip().strip("'\"")
    return values


async def main():
    e = env()
    client = AsyncOpenAI(api_key=e["JUDGE_LLM_API_KEY"] if "JUDGE_LLM_API_KEY" in e else e["OPENAI_API_KEY"],
                         base_url=e["OPENAI_BASE_URL"])
    data = json.load(open(ROOT / "data/locomo10.json"))
    items = []
    for sample in data:
        turns = {t["dia_id"]: t for k, v in sample["conversation"].items()
                 if k.startswith("session_") and isinstance(v, list) for t in v}
        for pos, qa in enumerate(sample["qa"]):
            if qa["category"] != 1:
                continue
            ev = "\n".join(f"[{d}] {turns[d]['speaker']}: {turns[d]['text']}" for d in qa.get("evidence", [])
                           if d in turns)
            items.append({"qid": f"{sample['sample_id']}:{pos}", "question": qa["question"],
                          "answer": str(qa["answer"]), "evidence_ids": qa.get("evidence", []), "evidence": ev})
    sem = asyncio.Semaphore(10)
    usage = {"in": 0, "out": 0}

    async def one(item):
        async with sem:
            for attempt in range(3):
                try:
                    r = await client.chat.completions.create(
                        model="gpt-4o-mini", temperature=0, response_format={"type": "json_object"},
                        messages=[{"role": "user", "content": PROMPT.format(**item)}])
                    usage["in"] += r.usage.prompt_tokens
                    usage["out"] += r.usage.completion_tokens
                    label = json.loads(r.choices[0].message.content)
                    assert label["type"] in ("aggregation", "comparison", "chain")
                    return {"qid": item["qid"], "question": item["question"], **label}
                except Exception as exc:  # noqa: BLE001
                    if attempt == 2:
                        return {"qid": item["qid"], "question": item["question"], "type": None, "error": str(exc)}

    out = await asyncio.gather(*(one(i) for i in items))
    path = ROOT / "data/questions/multi_hop_types.json"
    path.write_text(json.dumps({"model": "gpt-4o-mini", "prompt": PROMPT, "labels": out}, indent=1, ensure_ascii=False))
    from collections import Counter
    print(Counter(o["type"] for o in out), usage,
          f"cost ${usage['in'] * 0.15e-6 + usage['out'] * 0.6e-6:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
