"""Probe relayrouter: list models (jev / gpt-4o-mini) and try one tiny JEV decision call. Never prints the key."""
import json, sys, urllib.request, urllib.error
from pathlib import Path

def load_env(p):
    out = {}
    for line in Path(p).read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1); out[k.strip()] = v.strip().strip("'\"")
    return out

env = load_env(sys.argv[1]); KEY = env["OPENAI_API_KEY"]; BASE = env["OPENAI_BASE_URL"].rstrip("/")
def call(url, payload=None):
    req = urllib.request.Request(url, data=None if payload is None else json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r: return r.status, r.read().decode()
    except urllib.error.HTTPError as e: return e.code, e.read().decode()[:400]
    except Exception as e: return -1, repr(e)[:300]

st, body = call(BASE + "/models")
print("models status", st)
try:
    ids = [m["id"] for m in json.loads(body)["data"]]
    print("n models", len(ids)); print("match:", [i for i in ids if any(s in i.lower() for s in ("jev", "typesafe", "zev", "4o-mini"))])
except Exception: print(body[:300])

payload = {"model": "typesafe/jev-1.14-20261014",
  "state": json.dumps({"original_question": "When did Caroline go to the LGBTQ support group?", "previously_retrieved_evidence": []}),
  "questions": {"candidate_a": {"type": "noul", "instructions": {"question": "Does this candidate supply a necessary fact to answer the original question?",
      "candidate_title": "conv-26 session_1 (8 May 2023)", "candidate_passage": "Caroline: I went to a LGBTQ support group yesterday and it was so powerful."},
      "criteria": {"true": "supplies a necessary fact", "false": "merely related background"}}}}
root = BASE[:-3] if BASE.endswith("/v1") else BASE
for url in (BASE + "/decisions", root + "/api/alpha/decisions", root + "/alpha/decisions", BASE + "/alpha/decisions"):
    st, body = call(url, payload); print("\nPOST", url, "->", st); print(body[:400])
    if st == 200: break
