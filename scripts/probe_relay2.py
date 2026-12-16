import json, sys, runpy
from pathlib import Path
ns = {}
src = Path(sys.argv[0]).with_name("probe_relay.py").read_text().split("st, body = call(BASE")[0]
sys.argv = [sys.argv[0], sys.argv[1]]; exec(src, ns)
call, BASE = ns["call"], ns["BASE"]
st, body = call(BASE + "/models")
for m in json.loads(body)["data"]:
    if "jev" in m["id"]: print(json.dumps(m)[:600])
payload = {"model": "jev-1.14.0",
  "state": json.dumps({"original_question": "When did Caroline go to the LGBTQ support group?", "previously_retrieved_evidence": []}),
  "questions": {"candidate_a": {"type": "noul", "instructions": {"question": "Does this candidate supply a necessary fact to answer the original question?",
      "candidate_title": "conv-26 session_1 (8 May 2023)", "candidate_passage": "Caroline: I went to a LGBTQ support group yesterday and it was so powerful."},
      "criteria": {"true": "supplies a necessary fact", "false": "merely related background"}},
    "candidate_b": {"type": "noul", "instructions": {"question": "Does this candidate supply a necessary fact to answer the original question?",
      "candidate_title": "conv-26 session_1 (8 May 2023)", "candidate_passage": "Melanie: I painted a sunrise over the lake last week."},
      "criteria": {"true": "supplies a necessary fact", "false": "merely related background"}}}}
root = BASE[:-3]
for url in (BASE + "/systemone", root + "/systemone", BASE + "/decisions/jev", root + "/v1/alpha/decisions"):
    st, body = call(url, payload); print("\nPOST", url, "->", st); print(body[:500])
    if st == 200: break
