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
