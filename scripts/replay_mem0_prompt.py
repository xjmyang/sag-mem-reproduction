"""Experiment B: replay saved SAG-Mem retrieval with Mem0's public answer prompt.

Retrieval is NOT re-run: the upstream verified replay (reproduction/experiments/lite/replay.py)
re-checks every cached context against its hash and calls only the reader and judge.
The only change is the reader call, which follows Mem0's evaluation code at commit ec1d7a4:
  evaluation/src/zep/search.py -> Template(ANSWER_PROMPT_ZEP).render(memories=..., question=...)
  messages=[{"role": "system", "content": answer_prompt}], temperature=0.0
ANSWER_PROMPT_ZEP (single memory block) is used because SAG returns one mixed-speaker block of
raw messages; the per-speaker ANSWER_PROMPT would require splitting the chunks.
The judge (Mem0 ACCURACY_PROMPT) is unchanged. Upstream files are not modified.

Usage:
  python scripts/replay_mem0_prompt.py render            # free: print one rendered prompt
  python scripts/replay_mem0_prompt.py smoke N            # paid, N reader calls only, no judge
  python scripts/replay_mem0_prompt.py replay [--resume]  # paid: full reader+judge replay
"""
import ast
import asyncio
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "SAG-Mem-Benchmark"
PROMPTS_FILE = ROOT / "data" / "mem0_prompts" / "prompts.py"
PROMPTS_SHA256 = "cda3e779c976a7bfb214dee600047b0753bff74103f0e755d22e985b4d080f79"
MEM0_COMMIT = "ec1d7a45d3d0a11894a16cd7d05d6ba0257141f6"
import os as _os  # REPLAY_SOURCE / REPLAY_OUTPUT override the experiment-B paths (used for the chain runs)
SOURCE = Path(_os.environ.get("REPLAY_SOURCE", ROOT / "results" / "full" / "sag-mem" / "run.jsonl")).resolve()
OUTPUT = Path(_os.environ.get("REPLAY_OUTPUT", ROOT / "results" / "full" / "sag-mem-mem0prompt" / "run.jsonl")).resolve()
PROFILE = "qwen"  # output grouping only; real models come from upstream .env (gpt-4o-mini)


def load_prompt() -> str:
    data = PROMPTS_FILE.read_bytes()
    if hashlib.sha256(data).hexdigest() != PROMPTS_SHA256:
        raise SystemExit("Mem0 prompts.py does not match the pinned download")
    for node in ast.parse(data).body:  # parse, never exec, the downloaded file
        if isinstance(node, ast.Assign) and node.targets[0].id == "ANSWER_PROMPT_ZEP":
            return node.value.value
    raise SystemExit("ANSWER_PROMPT_ZEP not found")


ANSWER_PROMPT_ZEP = load_prompt()
# Template uses only {{memories}} and {{question}} and has no trailing newline, so a single-pass
# substitution is identical to jinja2.Template(...).render(...) (jinja2 is not installed here).
_VAR = re.compile(r"\{\{(memories|question)\}\}")


def render(memories: str, question: str) -> str:
    values = {"memories": memories, "question": question}
    return _VAR.sub(lambda m: values[m.group(1)], ANSWER_PROMPT_ZEP)


def patch_reader():
    sys.path.insert(0, str(UPSTREAM))
    from src.harness import reader_grader
    from src.harness.reader_grader import ReaderCall, ReaderGrader

    async def respond(self, context, question, system_prompt=None):
        # Same source-tag stripping as upstream ReaderGrader.respond; system_prompt is ignored.
        context = re.sub(r"\[session\s+[^\]\r\n]+\][ \t]*", "", context)
        start = time.perf_counter()
        completion = await self._reader_client.chat.completions.create(
            model=self.reader_model,
            messages=[{"role": "system", "content": render(context, question)}],
            temperature=0.0,
        )
        if not completion.choices or not completion.choices[0].message.content:
            raise ValueError("Reader returned no answer text")
        usage = completion.usage
        return ReaderCall(hypothesis=completion.choices[0].message.content,
                          duration=time.perf_counter() - start,
                          prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                          completion_tokens=getattr(usage, "completion_tokens", 0) or 0)

    ReaderGrader.respond = respond
    return reader_grader


def source_rows():
    rows = {}
    for line in SOURCE.open():
        row = json.loads(line)
        rows[row["question_id"]] = row
    return rows


def main(argv):
    import os
    os.chdir(UPSTREAM)  # upstream reads .env from its own directory
    mode = argv[0] if argv else "render"
    rows = source_rows()
    if mode == "render":
        row = next(r for r in rows.values() if r["target"]["category"] == "2")
        print(render(row["reader_context"], row["question"])[:3000])
        print("...\nprompt sha256:", hashlib.sha256(ANSWER_PROMPT_ZEP.encode()).hexdigest())
        return 0
    patch_reader()
    sys.path.insert(0, str(UPSTREAM))
    if mode == "smoke":
        from reproduction.experiments.shared.runtime import PROFILES, PaperReader, RequestLedger
        n = int(argv[1]) if len(argv) > 1 else 5
        out = Path(os.environ.get("SMOKE_DIR", "/tmp")) / "smoke_requests.jsonl"

        async def go():
            ledger = RequestLedger(out)
            reader = PaperReader(PROFILES[PROFILE], ledger)
            try:
                for row in [r for r in rows.values() if not r["grade"]][:n]:
                    call = await reader.respond(row["reader_context"], row["question"])
                    print(json.dumps({"qid": row["question_id"], "q": row["question"], "gold": row["gold_answer"],
                                      "old": row["hypothesis"], "new": call.hypothesis,
                                      "in": call.prompt_tokens, "out": call.completion_tokens},
                                     ensure_ascii=False))
            finally:
                await reader.aclose()
                ledger.close()
        asyncio.run(go())
        return 0
    if mode == "replay":
        from reproduction.experiments.lite.replay import replay
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        meta = {"experiment": "B: SAG-Mem retrieval + Mem0 public answer prompt",
                "mem0_commit": MEM0_COMMIT, "mem0_prompt": "ANSWER_PROMPT_ZEP",
                "mem0_prompts_file_sha256": PROMPTS_SHA256,
                "answer_prompt_sha256": hashlib.sha256(ANSWER_PROMPT_ZEP.encode()).hexdigest(),
                "reader_message_layout": "single system message, temperature 0.0",
                "source": str(SOURCE), "judge": "unchanged (Mem0 ACCURACY_PROMPT)"}
        (OUTPUT.parent / "experiment_b.json").write_text(json.dumps(meta, indent=2))
        return asyncio.run(replay(SOURCE, OUTPUT, PROFILE, "--resume" in argv, concurrency=10))
    raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
