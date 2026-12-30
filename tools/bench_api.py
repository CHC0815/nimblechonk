#!/usr/bin/env python3
"""Benchmarks a running `nimblechonk serve` through its API (standard library only).

  nimblechonk serve --no-disk-spillover --usage "$(mktemp -u)"     # no state from earlier runs
  python3 tools/bench_api.py workloads [--repeat 5]
  python3 tools/bench_api.py context --text FILE [--sizes 1000,8000,32000] [--repeat 2]

workloads: three prompts, greedy, 256 tokens. "first" is the first pass; the median, minimum and maximum are taken over
           --repeat passes after two further warm-up passes (experts in use move to the VRAM meanwhile).
context:   prompts of about N tokens cut from FILE, a new part for every pass so that no prefix is cached. "decode" are the
           first 256 tokens after the prefill, "again" the same request repeated. Check "reused" for actual cache reuse.
Rates are the server's own (GET /api/stats): prefill and decode time are measured separately.
"""
import argparse
import json
import statistics
import time
import urllib.request

WORKLOADS = {
    "math": "Prove by induction that the sum of the first n odd positive integers equals n squared, then compute the sum "
            "of the first 50 odd integers step by step.",
    "code": "Write a clean C++20 lock-free SPSC ring buffer with cache-line padding and acquire/release atomics.",
    "text": "Explain how the invention of the printing press changed European society, in several detailed paragraphs.",
}


def ask(url, prompt, max_tokens=256):
    return chat(url, [{"role": "user", "content": prompt}], max_tokens)[1]


def chat(url, messages, max_tokens):
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    started_at = time.time()
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as r:
        response = json.loads(r.read())
    wall_ms = (time.monotonic() - start) * 1000
    # The server may finish sending the response before publishing its stats.
    deadline = time.monotonic() + 2
    while True:
        with urllib.request.urlopen(url + "/api/stats", timeout=10) as r:
            stats = json.load(r)
        last = stats["last"]
        recent = stats.get("requests") or [{}]
        if last.get("id", recent[0].get("id")) == response["id"]:
            last["wall_ms"] = round(wall_ms, 3)
            last["started_at"] = started_at
            return response, stats
        if time.monotonic() >= deadline:
            raise RuntimeError(f"No matching metrics for {response['id']}. Run on an idle server.")
        time.sleep(0.01)


def measure(a, prompt, name, index):
    row = ask(a.url, prompt)["last"]
    if "vram_hits" in row:
        total = sum(row[k] for k in ("vram_hits", "ram_hits", "misses", "inflight"))
        pairs = row["mtp_kept"] + row["mtp_dropped"]
        row["vram_pct"] = round(100 * row["vram_hits"] / total, 2) if total else None
        row["mtp_pct"] = round(100 * row["mtp_kept"] / pairs, 2) if pairs else None
    if a.jsonl:
        print(json.dumps(dict(workload=name, run=index, **row)), file=a.jsonl, flush=True)
    if a.details:
        fields = ("wall_ms", "ttft_ms", "gap_p50_ms", "gap_p95_ms", "gap_p99_ms", "gap_max_ms",
                  "ingest_gpu_idle_ms", "refill_ms", "io_wait_ms", "vram_pct", "mtp_pct", "cache_mode")
        print(f"{name} #{index}", *(f"{k}={row[k]}" for k in fields if row.get(k) is not None), flush=True)
    return row


def workloads(a):
    print(f"{'workload':<9} {'tokens':>6} {'first':>7} {'median':>7} {'min':>7} {'max':>7}   tok/s")
    for name, prompt in WORKLOADS.items():
        s = [measure(a, prompt, name, i) for i in range(3 + a.repeat)]
        t = [x["decode_tps"] for x in s]
        w = t[3:]
        print(f"{name:<9} {s[-1]['gen_tokens']:>6} {t[0]:>7.1f} {statistics.median(w):>7.1f} {min(w):>7.1f} {max(w):>7.1f}", flush=True)


def context(a):
    text = open(a.text, encoding="utf-8", errors="replace").read()
    task = "\n\nSummarize the text above in detail."
    # characters per token of this text
    n = min(6000, len(text))
    ratio = n / ask(a.url, text[-n:] + task, 1)["last"]["prompt_tokens"]
    print(f"{'prompt':>7} {'cached':>6} {'prefill':>8} {'decode':>7} {'again':>7} {'reused':>7}")
    at = 0
    for size in (int(x) for x in a.sizes.split(",")):
        for i in range(a.repeat):
            chars = int(size * ratio)
            if at + chars > len(text):
                raise SystemExit(f"--text is too short: {len(text)} characters, {at + chars} needed")
            prompt = text[at:at + chars] + task
            at += chars
            s = measure(a, prompt, f"context-{size}", i)
            again = measure(a, prompt, f"again-{size}", i)
            print(f"{s['prompt_tokens']:>7} {s['cached_tokens']:>6} {s['prefill_tps']:>8.0f} {s['decode_tps']:>7.1f} {again['decode_tps']:>7.1f} {again['cached_tokens']:>7}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["workloads", "context"])
    p.add_argument("--url", default="http://127.0.0.1:4001")
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--sizes", default="1000,8000,32000")
    p.add_argument("--text")
    p.add_argument("--details", action="store_true", help="print per-request timings and cache metrics")
    p.add_argument("--jsonl", type=argparse.FileType("x"), help="write each measured request to a new JSONL file")
    a = p.parse_args()
    a.repeat = a.repeat or (5 if a.mode == "workloads" else 2)
    if a.mode == "context" and not a.text:
        p.error("context needs --text FILE")
    workloads(a) if a.mode == "workloads" else context(a)
