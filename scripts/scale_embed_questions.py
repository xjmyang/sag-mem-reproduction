"""Embed the LongMemEval question texts only (small; lets scale_variants.py start before all chunks are done).
Writes results/indexes/scale/qemb.f16.npy and q_emb.json, adds tokens to results/scale_stage0/embedding_usage.json."""
import json
import threading
from pathlib import Path

import numpy as np

from scale_embed import DIR, PRICE_PER_M, env, post, questions

ROOT = Path(__file__).resolve().parents[1]
qs = questions()
ids = sorted(qs)
base, key = env()
usage, lock = {"tokens": 0, "requests": 0}, threading.Lock()
vecs = np.concatenate([post(base, key, [qs[i] for i in ids[s:s + 100]], usage, lock) for s in range(0, len(ids), 100)])
np.save(DIR / "qemb.f16.npy", vecs.astype(np.float16))
(DIR / "q_emb.json").write_text(json.dumps({q: i for i, q in enumerate(ids)}))
path = ROOT / "results/scale_stage0/embedding_usage.json"
print("questions embedded", len(ids), usage, "cost $%.5f" % (usage["tokens"] / 1e6 * PRICE_PER_M))
(ROOT / "results/scale_stage0/question_embedding_usage.json").write_text(json.dumps(usage))
