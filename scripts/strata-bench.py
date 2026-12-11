#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible endpoint (Strata or llama.cpp) with streaming.

Measures TTFT (prompt read) and decode speed on a synthetic prompt of a
requested size, using a unique nonce so no prefix cache can be reused.

Usage:
  python scripts/strata-bench.py --prompt-chars 4000 --max-tokens 64 --tag short
  python scripts/strata-bench.py --prompt-chars 1000000 --max-tokens 32 --tag 256k
"""
import argparse
import json
import os
import sys
import time
import urllib.request
import uuid

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
         "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
         "xray yankee zulu system memory engine context model token inference")


def build_prompt(chars, nonce):
    head = (f"Session {nonce}. Read the notes below and then answer the question "
            "at the end in three sentences. Put DONE on its own last line.\n\nNOTES:\n")
    tail = ("\n\nQUESTION: In three sentences, summarize what kind of text the notes "
            "above contain, and end with DONE.")
    body_len = max(0, chars - len(head) - len(tail))
    words_list = WORDS.split()
    words = " ".join(words_list[i % len(words_list)]
                     for i in range((body_len // 6) + 1))
    return head + words[:body_len] + tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8090")
    ap.add_argument("--key", default=os.environ.get("STRATA_API_KEY", ""))
    ap.add_argument("--model", default="")
    ap.add_argument("--prompt-chars", type=int, default=4000)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--timeout", type=float, default=3600)
    args = ap.parse_args()

    key = args.key
    if not key:
        sys.exit("set --key or STRATA_API_KEY")

    model = args.model
    if not model:
        req = urllib.request.Request(args.base + "/v1/models",
                                     headers={"Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=30) as r:
            model = json.load(r)["data"][0]["id"]

    nonce = uuid.uuid4().hex
    prompt = build_prompt(args.prompt_chars, nonce)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        args.base + "/v1/chat/completions", data=data,
        headers={"Authorization": "Bearer " + key,
                 "Content-Type": "application/json"})

    started = time.time()
    ttft = None
    chunks = 0
    usage = None
    text_len = 0
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    if ttft is None:
                        ttft = time.time() - started
                    chunks += 1
                    text_len += len(piece)
    wall = time.time() - started

    prompt_tokens = (usage or {}).get("prompt_tokens")
    completion_tokens = (usage or {}).get("completion_tokens") or chunks
    decode = (completion_tokens - 1) / (wall - ttft) if ttft and wall > ttft else None
    prefill = prompt_tokens / ttft if prompt_tokens and ttft else None

    result = {
        "tag": args.tag,
        "model": model,
        "prompt_chars": len(prompt),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft or 0, 3),
        "wall_s": round(wall, 3),
        "prefill_tps": round(prefill, 1) if prefill else None,
        "decode_tps": round(decode, 1) if decode else None,
        "text_chars": text_len,
    }
    out = os.path.join(os.path.dirname(__file__), "..", "bench-results",
                       f"strata-{args.tag}.json")
    out = os.path.abspath(out)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
