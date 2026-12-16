"""Write noise-injected LoCoMo files for stage 1 (same construction as noise_stage0.noisy_sample).

Each target conversation keeps its own qa list; sessions of the next N conversations (rotating) are
appended with speakers renamed to the target's speakers and dia_ids prefixed "N{j}:".
Also writes a 20-question pilot list (first 10 multi-hop ids of conv-26 and of conv-41).

Usage: python scripts/make_noise_data.py 3,5,9 [SOURCE.json OUT_PREFIX]
  SOURCE (default data/locomo10.json) supplies the targets; distractors always come from the original LoCoMo.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from noise_stage0 import DATA, noisy_sample  # noqa: E402


def main():
    levels = [int(x) for x in sys.argv[1].split(",")]
    targets = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
    prefix = sys.argv[3] if len(sys.argv) > 3 else "locomo10"
    out = ROOT / "data" / "noise"
    out.mkdir(parents=True, exist_ok=True)
    for n in levels:
        data = [noisy_sample(t, n, targets) for t in range(len(DATA))]
        path = out / f"{prefix}_n{n}.json"
        path.write_text(json.dumps(data, ensure_ascii=False))
        turns = sum(len(v) for s in data for k, v in s["conversation"].items()
                    if k.startswith("session_") and not k.endswith("date_time"))
        print(f"{path.name}: {turns} turns, {path.stat().st_size / 1e6:.1f} MB")
    if targets is not None:
        return
    mh = json.load(open(ROOT / "data/questions/multi_hop.json"))
    # pilot: 10 multi-hop from each of two conversations, deterministic (first in file order)
    pilot = [q for q in mh if q.startswith("conv-26:")][:10] + [q for q in mh if q.startswith("conv-41:")][:10]
    (ROOT / "data/questions/noise_pilot_mh.json").write_text(json.dumps(pilot, indent=0))


if __name__ == "__main__":
    main()
