![NimbleChonk](assets/logos/nimblechonk-logo.png)

> **Only tested and maintained for NVIDIA Blackwell. PRs for support of others is welcome.**

**Fast, lean, Linux-first native C++20/CUDA/AVX-512 inference engine & OpenAI server for full native MXFP4 Mistral 5 Nano 95B-A7B on consumer hardware.**

- **Up to 202.2 tok/s** warm decode (193–202 tok/s math/reasoning, **157.8 tok/s** code, **161.4 tok/s** non-speculative B=1) and **1,804 tok/s** 30K prefill on **RTX 5070 Ti 16 GB + Ryzen 9 9900X + 30 GiB RAM + NVMe** — keeping all 14,336 routed MoE experts in **full native MXFP4** with zero 2-bit degradation.
- Clean two-part architecture: **`core/`** (Blackwell `fma.rn.f16x2` MXFP8 dense projections, `L2::evict_first` + Q8 `__dp4a` MXFP4 experts, Zen 5 AVX-512 multi-input `vpshufb`/`vpdpbusd` `experts2.ncx`, `io_uring` `O_DIRECT`, exclusive 3-tier VRAM/RAM/NVMe paging, MTP B=2 & sub-ms Q8 DFlash2 speculative decoding, DuoAttention Sink+Window KV compaction) and **`handling/`** (YAML config, Hard+Soft CPU/RAM/VRAM guardrails, True Multi-Branch Compressed-Edge Radix Trie + System-Prompt Root Anchoring + NVMe Spillover, OpenAI streaming API on `:4001`, NemoChonk Strata web console).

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

Hardware: **AMD Ryzen 9 9900X** (12C/24T, Zen 5 AVX-512), **NVIDIA RTX 5070 Ti 16 GB** (`sm_120`, CUDA 13.5), **30 GiB DDR5**, NVMe SSD, Arch Linux (`linux-zen`), model: **Mistral 5 Nano 95B-A7B Heretic** (**full native MXFP4** — 51.4 GiB weights, zero 2-bit degradation).

### Speed & Precision Highlights (Default Fastest Config Out of the Box)

| Configuration / Workload | Weights / Precision | Decode Speed | Prefill / Latency | Fast-Memory Footprint |
|---|---|---:|---:|---|
| **NimbleChonk Default** (`dense_fp8` + `MTP B=2` + `head2`) — **Math / Reasoning** | **Native MXFP4** experts + MXFP8 GDP + exact BF16 head | **202.2 tok/s** *(193–202)* | **176.9 tok/s** short / **1,804 tok/s** 30K | 2,899 VRAM + 8,148 compact RAM (`77.1%` resident) |
| **NimbleChonk Default** (`dense_fp8` + `MTP B=2` + `head2`) — **Code (C++20)** | **Native MXFP4** experts + MXFP8 GDP + exact BF16 head | **157.8 tok/s** | **164.5 tok/s** | 67.9–70.6% VRAM hit rate |
| **NimbleChonk Plain B=1** (`dense_fp8` + `head2`, no speculation) | **Native MXFP4** experts + MXFP8 GDP + exact BF16 head | **161.4 tok/s** | `0.00` SSD misses/tok | 79.0% VRAM hit rate |
| **NimbleChonk + DFlash2 B=4** (`--dflash`, Q8 `__dp4a` + CUDA Graphs) | **Native MXFP4** experts + MXFP8 GDP/head + Q4 drafter | **145.3 tok/s** | **0.91 ms/round** draft (`2.11×` vs v0) | `cos=0.999997` GPU/CPU parity |
| *Earlier Baseline* (BF16 dense + B=1, pre-optimization) | Native MXFP4 experts + BF16 GDP | *130.0 – 133.6 tok/s* | — | *2,735 VRAM + 7,683 RAM* |
| *Standard `mmap` CPU/GPU Offload* (16 GB VRAM, 30 GiB RAM) | 2–3 bit requantized GGUF | *~5 – 35 tok/s* | Heavy page-cache thrash | Noticeable squared-ReLU quality loss |

> **Note:** Only GDP mixer projections are quantized to MXFP8 (`core.dense_fp8: true`), causing a `0.39%` (`1/256`) top-1 match reduction and `0.00023` median KLD (`0.0021` mean KLD) for a `20%+` performance uplift (`--dense-fp8 off` keeps them bit-exact BF16). All 14,336 routed MoE experts stay full native MXFP4 and `lm_head` stays certified exact BF16 (`head2`).

### Subsystem Benchmarks

| Subsystem | Measured Result | Details |
|---|---:|---|
| **30K Context Layer-Major Prefill** | **1,804 tok/s** | 30.4K tokens ingested in 16.8 s via graded `io_uring` ring |
| **Multi-Branch Radix Trie (`radix-rewind` / `msg-continue`)** | **< 2 ms rewind** | Compressed-edge trie + automatic system+tools `"root"` anchor + Tier 3.5 NVMe `O_DIRECT` spillover |
| **Linux `io_uring` `O_DIRECT` Storage Engine** | **11.5 – 14.0 GiB/s** | Zero Linux page-cache double-buffering (`16/16` `t_linux_uring` pass) |
| **DuoAttention Sink+Window KV Compaction (`--kv-window`)** | **Byte-exact D2D** | Preserves all 45 GDP recurrent states while bounding attention KV VRAM (`20/20` `t_radix_kv` pass) |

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

# Interactive onboarding: builds (-j6 safe cap), links ~/.local/bin/nimblechonk,
# lets you select one or multiple models to install, and sets the active model in config.yaml:
#   [1] Base (MXFP4)                     — mistralai/NemoChonk-Nano-95B-A7B-Preview
#   [2] Abliterated (Heretic, Temporary) — synthetic0x/NemoChonk-Nano-95B-A7B-Heretic
#   [3] 3bpw (Quantized, Experimental)   — spiritbuun/NemoChonk-Nano-95B-A7B-EXL3-KFC-3.27bpw
./install.sh --setup-pi

# Or scriptable non-interactive install (e.g. install Base + Heretic, set Heretic active):
./install.sh --models base,heretic --active heretic --setup-pi
```

Inspect effective YAML configuration & start the server on `:4001`:

```bash
nimblechonk config
nimblechonk serve
```

### NimbleChonkXModel (`.ncxmodel`) — Pre-Packed Zero-Build Format

Instead of downloading 59 GiB of raw safetensors and spending ~155 GiB peak disk building `experts2.ncx` locally, NimbleChonk supports self-contained **`.ncxmodel`** bundles (`dense.safetensors` ~9.7 GiB + pre-compacted AVX-512 `experts2.ncx` ~44 GiB + `manifest.ncxmodel` + routing assets = **54 GiB total**, ready to run immediately at 202 tok/s):

- **Convert an existing local checkpoint:**
  ```bash
  python3 tools/ncx_pack.py --local-dir ~/models/heretic-mxfp4 \
    --existing-experts2 data/experts2.ncx --move-experts2 \
    --out ~/models/heretic-mxfp4.ncxmodel --name mistral-5-nano-heretic-mxfp4
  ```
- **Build & publish `.ncxmodel` directly to Hugging Face on free Google Colab CPU (zero local disk/bandwidth):**
  - **Base (MXFP4) → `Hamb1y/NemoChonk-Nano-95B-A7B-Base-NCX`:** [Open in Google Colab](https://colab.research.google.com/github/hamb1y/nimblechonk/blob/main/colab/pack_base_mxfp4_ncxmodel.ipynb)
  - **Abliterated (Heretic, Temporary) → `Hamb1y/NemoChonk-Nano-95B-A7B-Heretic-NCX`:** [Open in Google Colab](https://colab.research.google.com/github/hamb1y/nimblechonk/blob/main/colab/pack_heretic_mxfp4_ncxmodel.ipynb)

### Build Compact AVX-512 Expert Arena (`experts2.ncx`) Manually

If using a raw safetensors checkpoint instead of `.ncxmodel`:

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
  vram_reserve_soft_mb: 352.0  # Soft VRAM headroom target (2,899 VRAM expert slots on 16 GB)
  kv_window: 0                 # Optional DuoAttention Sink+Window KV cap (0 = exact DSA; e.g. 16384 bounds KV VRAM)
  kv_sink: 64                  # Initial sink tokens preserved during kv_window compaction

core:
  dense_fp8: true              # MXFP8 GDP dense weights (+1.06 GB VRAM = +320 more hot MXFP4 experts)
  mtp_spec: true               # Built-in MTP B=2 speculation (auto-disabled when dflash2.enabled)
  cpu_hard_cap_pct: 90         # Physical cores only (e.g. 10/12 on 9900X; ignores SMT)
  cpu_soft_cap_pct: 80         # Dynamic loadavg soft throttle

radix:
  enabled: true
  msg_continue: true
  disk_spillover: true         # Tier 3.5 NVMe session spillover + multi-branch compressed-edge Radix Trie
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
