#!/usr/bin/env python3
"""Benchmarks a running `nimblechonk serve` through its API (standard library only).

  nimblechonk serve --no-disk-spillover --usage "$(mktemp -u)"     # no state from earlier runs
  python3 tools/bench_api.py workloads [--repeat 5]
  python3 tools/bench_api.py context --text FILE [--sizes 1000,8000,32000] [--repeat 2]

workloads: three prompts, greedy, 256 tokens. "first" is the first pass; the median, minimum and maximum are taken over
           --repeat passes after two further warm-up passes (experts in use move to the VRAM meanwhile).
context:   prompts of about N tokens cut from FILE, a new part for every pass so that no prefix is cached. "decode" are the
           first 256 tokens after the prefill, "again" the same request repeated on the cached prefix.
Rates are the server's own (GET /api/stats): prefill and decode time are measured separately.
"""
import argparse
import json
import statistics
import urllib.request

WORKLOADS = {
    "math": "Prove by induction that the sum of the first n odd positive integers equals n squared, then compute the sum "
            "of the first 50 odd integers step by step.",
    "code": "Write a clean C++20 lock-free SPSC ring buffer with cache-line padding and acquire/release atomics.",
    "text": "Explain how the invention of the printing press changed European society, in several detailed paragraphs.",
}


def ask(url, prompt, max_tokens=256):
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        r.read()
    with urllib.request.urlopen(url + "/api/stats", timeout=10) as r:
        return json.load(r)


def workloads(a):
    print(f"{'workload':<9} {'tokens':>6} {'first':>7} {'median':>7} {'min':>7} {'max':>7}   tok/s")
    for name, prompt in WORKLOADS.items():
        s = [ask(a.url, prompt)["last"] for _ in range(3 + a.repeat)]
        t = [x["decode_tps"] for x in s]
        w = t[3:]
        print(f"{name:<9} {s[-1]['gen_tokens']:>6} {t[0]:>7.1f} {statistics.median(w):>7.1f} {min(w):>7.1f} {max(w):>7.1f}", flush=True)


def context(a):
    text = open(a.text, encoding="utf-8", errors="replace").read()
    task = "\n\nSummarize the text above in detail."
    # characters per token of this text
    n = 6000
    ratio = n / ask(a.url, text[-n:] + task, 1)["last"]["prompt_tokens"]
    print(f"{'prompt':>7} {'cached':>6} {'prefill':>8} {'decode':>7} {'again':>7}   tok/s")
    at = 0
    for size in (int(x) for x in a.sizes.split(",")):
        for _ in range(a.repeat):
            chars = int(size * ratio)
            if at + chars > len(text):
                raise SystemExit(f"--text is too short: {len(text)} characters, {at + chars} needed")
            prompt = text[at:at + chars] + task
            at += chars
            s, again = ask(a.url, prompt)["last"], ask(a.url, prompt)["last"]
            print(f"{s['prompt_tokens']:>7} {s['cached_tokens']:>6} {s['prefill_tps']:>8.0f} {s['decode_tps']:>7.1f} {again['decode_tps']:>7.1f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["workloads", "context"])
    p.add_argument("--url", default="http://127.0.0.1:4001")
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--sizes", default="1000,8000,32000")
    p.add_argument("--text")
    a = p.parse_args()
    a.repeat = a.repeat or (5 if a.mode == "workloads" else 2)
    if a.mode == "context" and not a.text:
        p.error("context needs --text FILE")
    workloads(a) if a.mode == "workloads" else context(a)
