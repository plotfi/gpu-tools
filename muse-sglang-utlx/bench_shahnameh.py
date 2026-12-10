#!/usr/bin/env python3
"""Time Shahnameh requests on the running server, without the profiler.

Each request streams, so time to first token (prefill of the ~184k-token prompt) and decode speed are measured
separately. The prefix cache is flushed before every request, so each one really prefills. Sampling isn't greedy:
output length and speculative acceptance vary run to run, so compare decode tok/s and TTFT, not total time alone.

    bench_shahnameh.py --url http://127.0.0.1:30000 --prompt prompts/shahnameh_full.json --key-file KEY \
        [-n 3] [--warmup 1] [--out results.jsonl] [--label tlx]
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request

# The shell's HTTP(S)_PROXY would route 127.0.0.1 through fwdproxy; talk to the server directly.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(url, body=None, key=None, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body or {}).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    return OPENER.open(req, timeout=timeout)


def one_request(url, payload):
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    t0 = time.perf_counter()
    ttft = None
    usage = {}
    text = []
    with post(f"{url}/v1/chat/completions", body) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    text.append(delta.get("content") or "")
    total = time.perf_counter() - t0
    completion = usage.get("completion_tokens") or 0
    decode_s = total - (ttft or total)
    return {
        "total_s": round(total, 3),
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": completion,
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "decode_tok_per_s": round((completion - 1) / decode_s, 1) if completion > 1 and decode_s > 0 else None,
        "answer_head": "".join(text)[:200],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--key-file", help="admin key, needed for /flush_cache")
    ap.add_argument("-n", type=int, default=3, help="timed requests")
    ap.add_argument("--warmup", type=int, default=1, help="untimed requests first (TLX kernels JIT on first use)")
    ap.add_argument("--max-tokens", type=int, help="override the prompt file's max_tokens (2000)")
    ap.add_argument("--label", default="", help="stored with each result, e.g. baseline or tlx")
    ap.add_argument("--out", help="append one JSON line per timed request")
    args = ap.parse_args()

    payload = json.load(open(args.prompt, encoding="utf-8"))
    if args.max_tokens:
        payload["max_tokens"] = args.max_tokens
    key = open(args.key_file).read().strip() if args.key_file else None
    try:
        with OPENER.open(f"{args.url}/get_server_info", timeout=30) as r:
            info = json.load(r)
    except Exception:  # noqa: BLE001 - informational only
        info = {}

    results = []
    for i in range(args.warmup + args.n):
        warm = i < args.warmup
        if key:
            post(f"{args.url}/flush_cache", key=key, timeout=120).read()
        r = one_request(args.url, payload)
        tag = "warm-up" if warm else f"run {i - args.warmup + 1}/{args.n}"
        print(f"{tag:10s} total {r['total_s']:7.2f} s  ttft {r['ttft_s'] or float('nan'):6.2f} s  "
              f"decode {r['decode_tok_per_s'] or float('nan'):6.1f} tok/s  completion {r['completion_tokens']} "
              f"(reasoning {r['reasoning_tokens']})", flush=True)
        if warm:
            continue
        r.update(label=args.label, prompt=args.prompt, time=time.strftime("%Y-%m-%d %H:%M:%S"),
                 speculative_num_draft_tokens=info.get("speculative_num_draft_tokens"))
        results.append(r)
        if args.out:
            with open(args.out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if not results:
        return
    if not key:
        print("note: no --key-file, so the prefix cache was not flushed; later requests may skip the prefill",
              file=sys.stderr)

    def med(k):
        vals = [r[k] for r in results if r[k] is not None]
        return statistics.median(vals) if vals else float("nan")

    print(f"median of {len(results)}: total {med('total_s'):.2f} s, ttft {med('ttft_s'):.2f} s, "
          f"decode {med('decode_tok_per_s'):.1f} tok/s, completion {med('completion_tokens'):.0f} tokens")


if __name__ == "__main__":
    main()
