"""Build --questions-file lists for SAG-Mem-Benchmark (LoCoMo temporal / multi-hop only).

IDs follow upstream src/data/loader.py: f"{sample_id}:{position}" (position = index in item["qa"]).
Category map follows upstream src/harness/locomo_metrics.py: 1=multi_hop, 2=temporal.

Usage: python3 -I scripts/make_question_files.py data/locomo10.json data/questions
"""
import json
import sys
from pathlib import Path

CATS = {1: "multi_hop", 2: "temporal"}
PILOT_CONVS = ("conv-26", "conv-30")  # 2 conversations for a cheap smoke/pilot run


def main(src: str, out_dir: str) -> None:
    data = json.loads(Path(src).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lists = {"multi_hop": [], "temporal": [], "pilot_mh_temp": []}
    for item in data:
        sid = str(item["sample_id"])
        for pos, qa in enumerate(item["qa"]):
            name = CATS.get(int(qa["category"]))
            if name is None:
                continue
            qid = str(qa.get("question_id") or f"{sid}:{pos}")
            lists[name].append(qid)
            if sid in PILOT_CONVS:
                lists["pilot_mh_temp"].append(qid)
    lists["mh_temp"] = lists["multi_hop"] + lists["temporal"]
    for name, ids in lists.items():
        (out / f"{name}.json").write_text(json.dumps(ids, indent=0), encoding="utf-8")
        print(f"{name}: {len(ids)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
