# Benchmarks on a CPU without AVX-512

Hardware: **Core i7-14700** (8P+12E, AVX2 and AVX-VNNI), **RTX 5070 Ti 16 GB** (driver 595.71.05, about 4 GiB in use by the desktop), 64 GB DDR5, Linux 6.18, GCC 15.3. Model: Mistral 5 Nano 95B-A7B Base, full native MXFP4. The desktop was running during all measurements.

## Decode by workload

Three greedy requests of 256 tokens. *Warm* is the median of passes 4–8, *first* is the first pass after the start of the server or the change of the prompt. Every value is one server run with a new usage file, in tok/s.

| Configuration | Runs | Math, warm | Code, warm | Text, warm | First pass |
|---|---:|---:|---:|---:|---:|
| Default (AVX-VNNI, MTP) | 3 | 179.3 / 179.3 / 184.4 | 174.9 / 176.7 / 178.1 | 135.5¹ / 182.8 / 180.6 | 127–137 |
| AVX2 (`NC_CPU_KERNEL=avx2`) | 2 | 177.2 / 177.6 | 178.0 / 178.5 | 181.1 / 182.7 | 128–137 |
| No speculation (`--mtp-spec off`) | 2 | 169.8 / 169.0 | 171.5 / 174.2 | 175.1 / 173.2 | 125–136 |

- AVX2 and AVX-VNNI are within about 2% of each other, which is no more than the difference between runs.
- MTP gains about 2% (code) to 6% (math) on these prompts, comparing the medians over the runs.

¹ In this run every pass of the prompt after the first was slow (78–145 tok/s), in the two other runs none was. The cause is not known.

## Context length

Default configuration. The prompts are cut from source code, a new part for every row, with nothing cached. *Decode* covers the first 256 tokens after the prefill, *again* repeats the request.

| Prompt tokens | Prefill tok/s | Decode tok/s | Again tok/s |
|---:|---:|---:|---:|
| 717 | 265 | 73.2 | 129.3 |
| 816 | 260 | 131.2 | 140.6 |
| 6,764 | 1,748 | 113.2 | 126.2 |
| 7,340 | 1,858 | 112.3 | 120.0 |
| 26,802 | 3,064 | 108.3 | 108.7 |
| 29,743 | 3,183 | 90.0 | 110.5 |
| 109,193 | 3,406 | 74.2 | 92.0 |

- A short prompt takes about 3 s regardless of its length, so its prefill rate is low.
- Decode is slower after a long prefill: the KV cache takes VRAM from the expert slab, and the experts move back in only gradually.

## CPU kernel

µs per expert with one input and with two inputs (MTP), 100 records of the bundle, one run (`build/t_compact --file experts2.ncx 100`).

| Threads | AVX2, 1 input | AVX-VNNI, 1 input | AVX2, 2 inputs | AVX-VNNI, 2 inputs |
|---:|---:|---:|---:|---:|
| 1 | 228.1 | 217.0 | 343.4 | 330.2 |
| 4 | 68.6 | 67.6 | 98.8 | 88.8 |
| 8 | 48.3 | 47.0 | 62.6 | 61.0 |
| 12 | 45.6 | 45.2 | 57.4 | 56.9 |
| 16 | 45.4 | 42.6 | 54.0 | 52.4 |

From 8 to 16 threads the time falls by only 6–14%, and 19 and 27 threads brought no consistent gain. This points to memory bandwidth as the limit, not the instruction set.

## Reproduce

```bash
nimblechonk serve --no-disk-spillover --usage "$(mktemp -u)"      # new usage file: no state from earlier runs
python3 tools/bench_api.py workloads
python3 tools/bench_api.py context --text FILE --sizes 1000,8000,32000
python3 tools/bench_api.py context --text FILE --sizes 128000 --repeat 1
```

`--sizes` is approximate; `FILE` needs about 1 MB of text for these sizes.

## Prompt replay and request telemetry (2026-12-30)

Compared the workspace build at `2a7f480` with request telemetry and a radix checkpoint before the final prompt token.
Same i7-14700, RTX 5070 Ti and Base model as above. The desktop used about 1.8 GiB of VRAM at startup.
The two servers started with 2,694 and 2,692 VRAM slots respectively, fresh usage files and disk spillover disabled.
Each ran 24 short requests followed by three source-code prompts, each sent twice. All returned 256 tokens at temperature 0.
One run per build, so small changes may be noise. The two builds were measured together with their respective cache behavior.
A separate CPU microbenchmark took 7.16 µs per synthetic 256-token request for the timer calls, gap vector,
sorting and percentile lookup (GCC -O3, median of seven batches of 20,000). This excludes inference, counter
snapshots, HTTP and JSON serialization.

| Prompt tokens | First request, before → after | Repeat, before → after | Repeat time saved | Tokens reused, before → after | Repeat decode tok/s, before → after |
|---:|---:|---:|---:|---:|---:|
| 1,180 | 5.37 → 5.17 s | 4.79 → 1.56 s | 67.4% | 0 → 1,179 | 129.75 → 164.82 |
| 9,657 | 6.84 → 6.76 s | 6.35 → 1.50 s | 76.4% | 0 → 9,656 | 123.58 → 172.02 |
| 32,537 | 12.95 → 13.27 s | 12.82 → 1.74 s | 86.5% | 0 → 32,536 | 100.82 → 148.70 |

Times include the HTTP request and the entire response, excluding the stats query. For the inputs, concatenate
`core/engine/*.cpp` in filename order, take character slices `[0:3000]`, `[5000:35000]`, `[40000:140000]`
and append the same summarization instruction as `tools/bench_api.py context`. The client used the same inputs for both builds.
Generated responses varied even within the baseline runs. These are timing measurements, not an output equivalence test.

The original checkpoint was one token too deep to replay the last token for logits. The new checkpoint lets all three
repeats use `radix-rewind`. Decode-time blocking refill took 221, 313 and 373 ms on the first requests and 0 ms on repeats.
On the first 1,180-token prompt, the GPU spent 1.81 s idle waiting for expert data during prefill.
The first 32,537-token decode slowed from 98.21 to 86.73 tok/s in this sample. More runs are needed to determine why.

The short prompts were below the 64-token checkpoint threshold. Warm median decode (passes 4–8) changed from
188.85 to 185.98 tok/s for math, 180.61 to 182.77 for code and 187.87 to 188.80 for text.
The median of the five per-request p99 token gaps was about 31 ms in each workload.

### Reading the new metrics

Run on an idle server. The client matches the chat completion ID with the last published stats.
The JSONL file must be new. Each line contains one measured request, excluding the context sizing probe.

```bash
python3 tools/bench_api.py workloads --details --jsonl workloads.jsonl
python3 tools/bench_api.py context --text FILE --details --jsonl context.jsonl
python3 tests/t_replay.py
```

- `wall_ms` is measured by the client. `ttft_ms` starts at server prefill and ends at the first token callback, excluding queueing, tokenization and prefix lookup.
- `gap_*_ms` measures intervals between callbacks, including bursts of certified tokens. Percentiles use nearest rank. With fewer than two tokens all gaps are zero.
- `ingest_gpu_idle_ms` is the part of `ingest_wait_ms` spent with the GPU idle during successful layer-major passes.
- `refill_ms` measures blocking expert refill during decode. `io_wait_ms` measures time spent waiting for expert reads in the tier provider's finish step.
- Decode routing counts are split across `vram_hits`, `ram_hits`, `misses` and `inflight`. Promotions move experts into VRAM, evictions drop RAM records to SSD.
- `mtp_pct` is the share of kept pairs among kept and dropped pairs. It is null if no pair ran.

## Cold prefill and VRAM refill (2026-12-30)

Three consecutive fresh server starts on the same i7-14700 and RTX 5070 Ti, using the Base bundle, default CPU dispatch,
no disk spillover and a new usage file each time. The baseline was `6127944` (already includes the replay fix).
The next run changed only compact expert conversion. The final run also reserved extra RAM slots for VRAM handovers
and limited the initial blocking refill to 32 ms. The servers started with 2,196, 2,213 and 2,214 VRAM slots respectively.

For each build, nine distinct greedy requests generated 256 tokens each. All started with zero cached tokens.
The short group covers 837–1,180 tokens (six prompts), the medium group 7,476 and 8,499 tokens, and the long
group a single prompt of 31,318 tokens. Values within groups are medians. TTFT uses the internal server timer.
Wall time includes generation and the HTTP round trip. One run per variant limits the precision of small differences.

| Metric | Baseline | Direct AVX2 | Direct AVX2 + RAM reserve and staged refill |
|---|---:|---:|---:|
| Short TTFT | 2.908 s | 2.163 s | 2.164 s |
| Short GPU idle during expert reads | 1.988 s | 0.791 s | 0.783 s |
| Short blocking refill | 208 ms | 120 ms | 32 ms |
| Short longest token gap | 260 ms | 172 ms | 77 ms |
| Short wall time | 4.951 s | 4.079 s | 3.903 s |
| Medium TTFT | 4.058 s | 3.451 s | 3.497 s |
| Medium wall time | 6.182 s | 5.489 s | 5.362 s |
| Long TTFT | 10.028 s | 9.830 s | 10.089 s |
| Long wall time | 12.723 s | 12.471 s | 11.958 s |
| Total decode misses across nine requests | 363 | 397 | 0 |
| Total wall time across nine requests | 55.74 s | 49.11 s | 46.24 s |

The final run took 17.1% less wall time in total. The RAM arena grew from 37.79 to 40.92 GiB.
The 32 ms budget covers the blocking phase only. Remaining uploads continue during decode.
The long prompt's TTFT rose by 0.6% over baseline. The short and medium groups benefited most from faster conversion.
We did not measure the extra RAM and the shorter refill budget independently.

For this comparison, concatenate `core/engine/*.cpp` in filename order at `6127944` and use the following character
ranges with the suffix and settings from the previous section. Run each once per server, in order.

```python
ranges = [(0, 3000), (5000, 8000), (10000, 13000), (15000, 18000), (20000, 23000),
          (25000, 28000), (35000, 60000), (65000, 90000), (100000, 200000)]
```

The standalone `build/t_compact --file experts2.ncx 100` conversion benchmark measured 930 µs per expert before
and 355 µs after the change on one thread. The conversion tests compare all output bytes with expansion followed
by the raw AVX2 inverse conversion for aligned and unaligned destinations, including synthetic all-dead records.
