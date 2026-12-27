![NimbleChonk](assets/logos/nimblechonk-logo.png)

**Fast, lean, Linux-first native C++20/CUDA/AVX-512 inference engine & OpenAI server for full native MXFP4 Mistral 5 Nano 95B-A7B on consumer hardware.**

- **133.6 tok/s** warm decode (`0.00` SSD misses/tok) and **1,804 tok/s** 30K prefill on **RTX 5070 Ti 16 GB + Ryzen 9 9900X + 30 GiB RAM + NVMe** — running full native **MXFP4** weights with zero 2-bit quantization loss.
- Clean two-part architecture: **`core/`** (kernels, `io_uring` `O_DIRECT`, exclusive 3-tier VRAM/RAM/NVMe paging, compact AVX-512 `experts2.ncx`, optional Q4/FP8 DFlash2 drafter) and **`handling/`** (YAML config, Hard+Soft CPU/RAM/VRAM guardrails, 5-tier Hybrid Radix + NVMe Spillover Cache, OpenAI streaming API on `:4001`, NemoChonk Strata web console).

---

## NemoChonk Strata Console

![NemoChonk Strata Web Panel](assets/nemochonk-panel.png)

Open `http://127.0.0.1:4001/` while `nimblechonk serve` is running for live telemetry:
- **28×16 Expert Strata Grid** (Solar Orange = VRAM resident, Abyssal Cyan = RAM resident, Slate = NVMe SSD)
- **Live Hard + Soft Guardrails Bar** (physical CPU cores, host RAM cap & OS reserve floor, GPU VRAM NVML floor, `experts2.ncx` status)
- **Hybrid Radix + NVMe Spillover Cache Inspector** (`msg-continue`, `exact-prefix`, `radix-rewind`, `nvme-radix`)
- Real-time decode/prefill sparklines, request log, and log ring buffer — single-file embedded HTML/JS with zero Node/Electron bloat.

---

## Measured Benchmarks

Hardware: **AMD Ryzen 9 9900X** (12C/24T, Zen 5 AVX-512), **NVIDIA RTX 5070 Ti 16 GB** (`sm_120`, CUDA 13.5), **30 GiB DDR5**, NVMe SSD, Arch Linux (`linux-zen`), model: `NemoChonk-Nano-95B-A7B-Heretic` (full native MXFP4).

| Benchmark | Measured Result | Notes |
|---|---:|---|
| **Warm Decode** (`experts2.ncx` + Zen 5 `vpshufb` + `mix11` + `draft_head`) | **133.6 tok/s** | 2,735 VRAM + 7,683 compact RAM slots (`72.7%` of experts in fast memory), `0.00` SSD misses/tok |
| **Cold Decode** (pass 1 with `experts2.ncx` + EMA/IDF topics) | **61.2 tok/s** | `2.48` misses/tok, drops to `0.00` misses/tok on pass 2 |
| **30K Context Prefill** | **1,804 tok/s** | 30.4K tokens ingested in 16.8 s |
| **Multi-turn Agentic Cache (`msg-continue`)** | **91% cached (0.34 s)** | Resilient to reasoning-content stripping in coding agents (`pi`, OpenAI clients) |
| **Edited / Forked History (`radix-rewind`)** | **89% cached (0.23 s)** | Restores deepest 30.2 MB GDP mixer-state checkpoint (or NVMe `nvme-radix` spillover) |
| **Linux `io_uring` `O_DIRECT` Storage Engine** | **14.0 GiB/s** | 16/16 `t_linux_uring` tests pass, zero Linux page-cache double-buffering |
| **Opt-in DFlash2 Q4 Drafter (`--dflash`)** | **1.625 ms/round** | 551 MB VRAM (`cos=1.0000000` GPU/CPU parity), batched `h2f_b3` `4.9 ms/round`, **+49% to +81%** on cold/greedy thinking (`2.12–2.33 acc/rnd`) |

---

## Architecture

```
nimblechonk/
├── core/                         # Part 1 — Pure high-speed inference ("goes brrrr")
│   ├── platform/                 # Native Linux io_uring O_DIRECT, THP, CUDA/NVML/NVRTC dlopen
│   ├── kernels/gpu/              # Blackwell CUDA NVRTC kernels (MXFP4 experts, mix11, batched head2, Q4/FP8 DFlash2)
│   ├── kernels/cpu/              # Zen 5 AVX-512 masked vpshufb + VNNI dpbusd + compact_avx512
│   ├── expfile/                  # Compact AVX-512 arena (experts.ncx + experts2.ncx)
│   ├── tier/                     # Exclusive 3-tier VRAM/RAM/SSD pager + online EMA/IDF active clustering
│   ├── prefill/                  # Layer-major segmented prefill + graded io_uring ring
│   ├── spec/                     # Certified draft-head + optional Quantized DFlash2 drafter
│   └── engine/                   # Single-thread CUDA-context Engine + CUDA graphs + doorbell overlap
├── handling/                     # Part 2 — Serving, caching, config & UI
│   ├── config/                   # Zero-dependency nested YAML config + CLI overrides
│   ├── radix/                    # 5-tier Hybrid Radix State Cache + NVMe spillover + idle shedding
│   ├── tokenizer/                # Tekken tokenizer + Mistral chat/tool-call streaming parser
│   ├── api/                      # Bounded 4-thread OpenAI HTTP/SSE server (:4001) + live Telemetry
│   ├── web/                      # NemoChonk Strata single-file dashboard
│   └── cli/                      # Unified CLI: serve | run | bench | sweep | topics-build | config
├── scripts/tune-linux.sh         # Safe bounded Linux limits, performance governor & IRQ steering
├── tools/                        # xf_expfile, xf_expfile2, bench_dflash2, topics_cluster.py
└── config/nimblechonk.example.yaml
```

---

## Quick Start (Single Command)

```bash
git clone https://github.com/hamb1y/nimblechonk.git
cd nimblechonk

# Build (-j6 safe cap), install ~/.local/bin/nimblechonk, init ~/.config/nimblechonk/config.yaml
# Optional flags: --setup-pi (configures Pi coding agent), --tune (sudo Linux tuning), --fastfiles (builds experts2.ncx)
./install.sh --setup-pi
```

Inspect effective YAML configuration & start the server on `:4001`:

```bash
nimblechonk config
nimblechonk serve
```

### Build Compact AVX-512 Expert Arena (`experts2.ncx`)

Recommended for maximum throughput (fits ~5% more experts in RAM and accelerates Zen 5 AVX-512 decoding):

```bash
./install.sh --fastfiles
# Or manually:
NC_CKPT=/path/to/checkpoint ./build/xf_expfile build --out data/experts.ncx
NC_CKPT=/path/to/checkpoint ./build/xf_expfile2 build --src data/experts.ncx --out data/experts2.ncx
```

### Linux Low-Latency Tuning (Optional, Reversible)

Applies bounded PAM/systemd limits (`memlock=4G` for hot KV/PCIe buffers only, `rtprio=20`, `nofile=65536`), RT safety cap (`sched_rt_runtime_us=900000`), `performance` CPU governor, and steers non-NVMe/non-GPU IRQs onto OS cores `0..1`:

```bash
sudo ./scripts/tune-linux.sh
# Restore defaults anytime:
sudo ./scripts/tune-linux.sh --reset
```

---

## Hard + Soft Resource Guardrails (`config.yaml`)

Every resource cap is YAML-configurable (`~/.config/nimblechonk/config.yaml`) and overridable via CLI flags to keep your desktop responsive under load:

```yaml
memory:
  ram_limit_gib: 24.0          # Hard ceiling on expert RAM arena
  ram_reserve_hard_gib: 3.0    # Hard /proc/meminfo MemAvailable floor
  ram_reserve_soft_gib: 4.0    # Soft floor (spills Radix checkpoints to NVMe when crossed)
  vram_reserve_hard_mb: 300.0  # NVML physical free VRAM hard floor
  vram_reserve_soft_mb: 512.0  # Soft VRAM headroom target

core:
  cpu_hard_cap_pct: 90         # Physical cores only (e.g. 10/12 on 9900X; ignores SMT)
  cpu_soft_cap_pct: 80         # Dynamic loadavg soft throttle

radix:
  enabled: true
  msg_continue: true
  disk_spillover: true         # Tier 3.5 NVMe session spillover + 300s idle shedding
  disk_cache_max_gb: 8.0
```

### Expert Active Clustering (`topics-build`)

Online exponential-forgetting EMA + IDF cluster weighting runs asynchronously on the background `topics::Worker` thread (zero decode hot-path latency). To build custom workload clusters from recorded routing traces using offline spherical k-means/e-means:

```bash
nimblechonk topics-build --traces data/routing-traces.bin --out data/experts-topics.bin --clusters 64
```

### Opt-in Quantized DFlash2 Speculative Decoding

```bash
nimblechonk serve --dflash /path/to/dflash2-nano --dflash-quant q4 --dflash-k 4 --dflash-block 4 --dflash-miss-gate 2.5
```

---

## License & Attribution

MIT License — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Built on kernels and tiering foundations from [ChonkStream](https://github.com/Straull/ChonkStream), Copyright (c) 2026 Straull (MIT License).
