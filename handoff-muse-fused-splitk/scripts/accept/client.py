"""Acceptance probe: run a fixed prompt set through /generate and report per-request and pooled accept length.

python -P client.py OUT_JSON [--long PROMPT_JSON ...]
Modes: greedy (temperature 0) and sampled (model defaults: temperature 1, top_k 64), 512 new tokens, sequential.
"""
import json, os, sys, time, urllib.request
os.environ["HF_HUB_OFFLINE"] = "1"  # never let transformers touch the Hub (it once moved refs/main to a weightless revision)
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from prompts import PROMPTS
from transformers import AutoTokenizer

URL = "http://127.0.0.1:30000/generate"
out_path = sys.argv[1]
longs = sys.argv[sys.argv.index("--long") + 1:] if "--long" in sys.argv else []
SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--meta-models--Muse-Spark-Open-816B-A42B/snapshots/0fb02478b02565b2ce7fc57e6051c91172774ac9")
tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def gen(text, params):
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True)
    if hasattr(ids, "keys"): ids = ids["input_ids"]
    ids = list(ids)
    body = json.dumps({"input_ids": ids, "sampling_params": params}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(opener.open(req, timeout=3600))
    m = r["meta_info"]
    return {"completion_tokens": m["completion_tokens"], "verify_ct": m.get("spec_verify_ct"),
            "accept_len": m.get("spec_accept_length"), "seconds": time.time() - t, "text": r["text"][:200],
            "spec": {k: v for k, v in m.items() if k.startswith("spec")}}

modes = {"greedy": {"temperature": 0.0, "max_new_tokens": 512},
         "sampled": {"temperature": 1.0, "top_k": 64, "top_p": 1.0, "max_new_tokens": 512}}
if os.environ.get("GREEDY_ONLY"):
    modes.pop("sampled")
res = {"modes": {}}
gen(PROMPTS[0], {"temperature": 0.0, "max_new_tokens": 64})  # warm-up
for mode, p in modes.items():
    rows = []
    for rep in range(1 if mode == "greedy" else 2):
        for i, pr in enumerate(PROMPTS):
            rows.append({"prompt": i, "rep": rep, **gen(pr, p)})
    for lp in longs:
        text = json.load(open(lp))["messages"][0]["content"]
        rows.append({"prompt": lp.rsplit("/", 1)[-1], "rep": 0, **gen(text, p)})
    toks = sum(r["completion_tokens"] for r in rows); vct = sum(r["verify_ct"] or 0 for r in rows)
    res["modes"][mode] = {"rows": rows, "tokens": toks, "verify_ct": vct, "pooled_accept": toks / max(vct, 1)}
    print(f"{mode}: {len(rows)} requests, {toks} tokens, {vct} verify steps, pooled accept {toks / max(vct, 1):.3f}", flush=True)
    for r in rows:
        if isinstance(r["prompt"], str): print(f"   long {r['prompt']}: accept {r['completion_tokens'] / max(r['verify_ct'] or 1, 1):.3f}")
json.dump(res, open(out_path, "w"), indent=1)
print("spec keys seen:", sorted(rows[0]["spec"]))
