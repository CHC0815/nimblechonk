![NimbleChonk](assets/logos/nimblechonk-logo.png)

> **Only tested and maintained for NVIDIA Blackwell. PRs for support of others is welcome.**

**Fast, lean, Linux-first native C++20/CUDA/AVX-512 inference engine & OpenAI server for full native MXFP4 Mistral 5 Nano 95B-A7B on consumer hardware.**

- **Up to 213.4 tok/s** warm decode (**174–178 tok/s** C++20 code, **161.4 tok/s** non-speculative B=1), **3,184 tok/s** 33K / **3,170 tok/s** 66K BF16 Tensor Core prefill, and **512K (`2^19`) context** on **RTX 5070 Ti 16 GB + Ryzen 9 9900X + 30 GiB RAM + NVMe** — keeping all 14,336 routed MoE experts in **full native MXFP4** with zero 2-bit degradation.
- Clean two-part architecture: **`core/`** (runtime GPU-arch dispatched `gpu/{blackwell,ada,ampere}` BF16 Tensor Core prefill for MXFP4 experts + FP8/BF16/P12 dense + RHT-128 NVFP4 GDP `wqkvg` + MXFP8 `wo`, optional RHT-64 6-bit `lm_head`, progressive GDDR7 FP8 K/V with optional zero-copy PCIe `kv_host_kv` for 8–12 GB GPUs / 1M ctx, `L2::evict_first` + Q8 `__dp4a` MXFP4 experts, `cpu/{avx512,avx2}` `experts2.ncx` + zero-VRAM CPU Pixtral ViT vision encoder, `io_uring` `O_DIRECT`, exclusive 3-tier VRAM/RAM/NVMe paging, MTP B=2 & sub-ms Q8 DFlash2 speculative decoding, DuoAttention Sink+Window KV compaction) and **`handling/`** (modular `http_proto` / `runtime` / `http_server` + YAML config, Hard+Soft CPU/RAM/VRAM guardrails, True Multi-Branch Compressed-Edge Radix Trie + Tier 1.25 Turn-Rewind + Identity-Checked Ancestor-Superseding NVMe Spillover, 12-worker OpenAI streaming API + `/api/stats` JSON on `:4001`, and a SvelteKit 5 web console).

---

## Web Console & JSON Telemetry API

Open `http://127.0.0.1:4001/` while `nimblechonk serve` is running for the built-in SvelteKit 5 console (`handling/web-svelte/build`):
- **Telemetry**: Live SSE stream (`GET /api/events`), decode/prefill throughput sparklines, stacked VRAM/RAM/CPU guardrail bars, 28-layer expert residency breakdown, CPU Pixtral vision status, and recent requests table with cache-mode pills (`msg-continue`, `radix-turn-rewind`, `radix-rewind`, `nvme-msg-continue`, `cold-reset`).
- **Multimodal Chat**: Streaming `/v1/chat/completions` playground with collapsible reasoning, drag/drop/paste image attachments (0 MiB VRAM CPU Pixtral ViT), and live layer/prefill progress.
- **Cache & Tokenizer**: Radix KV & NVMe spillover gauges, RAM checkpoints table, one-click Spill/Clear controls (`POST /api/cache/{spill,clear}`), and live `/v1/tokenize` counter.
- **JSON Stats API**: All panel metrics, tier hit rates, guardrails, checkpoints, vision stats, and logs are exposed at `GET /api/stats` (and `/api/stats.json`, `/api/metrics`, `/api/metrics.json`).

---

## Measured Benchmarks

Hardware: **AMD Ryzen 9 9900X** (12C/24T, Zen 5 AVX-512), **NVIDIA RTX 5070 Ti 16 GB** (`sm_120`, CUDA 13.5), **30 GiB DDR5**, NVMe SSD, Arch Linux (`linux-zen`), model: **Mistral 5 Nano 95B-A7B Heretic** (**full native MXFP4** — 51.4 GiB weights, zero 2-bit degradation).

### Speed & Precision Highlights (Default Fastest Config Out of the Box)

| Configuration / Workload | Weights / Precision | Decode Speed | Prefill / Context | Fast-Memory Footprint |
|---|---|---:|---:|---|
| **NimbleChonk Default** (`gdp_nvfp4` + `kv_host_kv` + `MTP 192` + `head2`) — **Peak / Math** | **Native MXFP4** experts + RHT-128 NVFP4 GDP + exact BF16 head | **213.4 tok/s** *(209–213)* | **512K (`2^19`) ctx**, `0 MiB` GPU K/V | **3,090 VRAM** + 7,468 RAM (`71%+` resident) |
| **NimbleChonk Default** (`gdp_nvfp4` + `kv_host_kv` + `MTP 192` + `head2`) — **Code (C++20)** | **Native MXFP4** experts + RHT-128 NVFP4 GDP + exact BF16 head | **177.6 tok/s** *(172–178)* | **512K (`2^19`) ctx**, `224 ms` TTFT | 75% VRAM / 25% RAM / 0.1% SSD |
| **NimbleChonk + `head_q6`** (`+ RHT-64 6-bit lm_head`, great for 12 GB GPUs) | **Native MXFP4** experts + RHT-128 NVFP4 GDP + 6-bit head | **142.5 tok/s** e2e | **512K (`2^19`) ctx** | **3,326 VRAM** (`+505` slots!) + 7,415 RAM |
| **NimbleChonk Plain B=1** (`dense_fp8` + `head2`, no speculation) | **Native MXFP4** experts + MXFP8 GDP + exact BF16 head | **161.4 tok/s** | `0.00` SSD misses/tok | 79.0% VRAM hit rate |
| **NimbleChonk + DFlash2 B=4** (`--dflash`, Q8 `__dp4a` + CUDA Graphs) | **Native MXFP4** experts + MXFP8 GDP/head + Q4 drafter | **145.3 tok/s** | **0.91 ms/round** draft (`2.11×` vs v0) | `cos=0.999997` GPU/CPU parity |
| *Earlier `dense_fp8` Default* (MXFP8 GDP, 256K VRAM KV) | Native MXFP4 experts + MXFP8 GDP | *202.2 peak / 157.8 code* | *256K ctx* | *2,821 VRAM + 7,782 RAM* |
| *Standard `mmap` CPU/GPU Offload* (16 GB VRAM, 30 GiB RAM) | 2–3 bit requantized GGUF | *~5 – 35 tok/s* | Heavy page-cache thrash | Noticeable squared-ReLU quality loss |

> **Note:** Default config quantizes GDP `wqkvg` with Random Hadamard-128 + Blackwell NVFP4 (`core.gdp_nvfp4: true`, keeping GDP `wo` in MXFP8), achieving **100.00% (`256/256`) Top-1 agreement** and **`0.00034` median KLD** (`0.0027` mean KLD, `+0.20%` PPL) vs canonical BF16 while freeing ~850 MiB VRAM. Progressive GDDR7 FP8 K/V (`memory.kv_host_kv: false`, `kv_grow: true`) uses only ~165 MB at 32K (~660 MB at 128K, reclaimed on reset) for **3,184 tok/s** prefill; set `memory.kv_host_kv: true` for zero-copy PCIe host-mapped K/V (`0 MiB` GPU K/V, `0.000000` extra KLD) on 8–12 GB GPUs or 1M-token contexts. All 14,336 routed MoE experts stay full native MXFP4 and `lm_head` stays certified exact BF16 (`head2`).

### Subsystem Benchmarks

| Subsystem | Measured Result | Details |
|---|---:|---|
| **33K / 66K Layer-Major Tensor Core Prefill** | **3,184 / 3,170 tok/s** | 33K in `10.39 s` / 66K in `20.84 s` (BF16 `mma.m16n8k16`, 100% verbatim buried-needle recall) |
| **Multi-Branch Radix Trie (`msg-continue` / `nvme-msg-continue`)** | **1.07 s 33K NVMe restore** | Compressed-edge trie + `"root"` anchor + restart-persistent Tier 1.5 NVMe `O_DIRECT` spillover |
| **Linux `io_uring` `O_DIRECT` Storage Engine** | **10.4 – 14.0 GiB/s** | Zero Linux page-cache double-buffering (`16/16` `t_linux_uring` pass) |
| **DuoAttention Sink+Window KV Compaction (`--kv-window`)** | **Byte-exact D2D** | Preserves all 45 GDP recurrent states while bounding attention KV VRAM (`20/20` `t_radix_kv` pass) |

---

## Architecture

```
nimblechonk/
├── core/                         # Part 1 — Pure high-speed inference ("goes brrrr")
│   ├── platform/                 # Native Linux io_uring O_DIRECT, THP, CUDA/NVML/NVRTC dlopen
│   ├── kernels/gpu/              # Runtime-dispatched GPU kernels: gpu/{blackwell,ada,ampere} + TC prefill + MXFP4/NVFP4/Q6/head2/DFlash2
│   ├── kernels/cpu/              # Runtime-dispatched CPU SIMD kernels: cpu/{avx512,avx2} (VNNI dpbusd + compact_avx512)
│   ├── expfile/                  # Compact AVX-512 arena (experts.ncx + experts2.ncx)
│   ├── tier/                     # Exclusive 3-tier VRAM/RAM/SSD pager + online EMA/IDF active clustering
│   ├── prefill/                  # Layer-major segmented prefill + graded io_uring ring
│   ├── spec/                     # Certified draft-head + optional Quantized DFlash2 drafter
│   ├── vision/                   # Native CPU Pixtral ViT (1.67B, AVX-512 BF16 / AVX2, 0 MiB VRAM) + PNG/JPEG/WebP decoder
│   └── engine/                   # Single-thread CUDA-context Engine + CUDA graphs + doorbell overlap
├── handling/                     # Part 2 — Serving, caching, config & UI
│   ├── config/                   # Zero-dependency nested YAML config + CLI overrides
│   ├── radix/                    # 5-tier Hybrid Radix State Cache + NVMe spillover + idle shedding
│   ├── tokenizer/                # Tekken tokenizer + Mistral chat/tool-call streaming parser
│   ├── api/                      # 12-worker OpenAI HTTP/SSE server (:4001) + live prefill/decode Telemetry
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
  ram_limit_gib: 0.0           # 0 = auto (total system RAM - 4 GiB); >0 = explicit GiB cap
  ram_reserve_hard_gib: 3.0    # Hard /proc/meminfo MemAvailable floor
  ram_reserve_soft_gib: 4.0    # Soft floor (spills Radix checkpoints to NVMe when crossed)
  vram_reserve_hard_mb: 300.0  # NVML physical free VRAM hard floor
  vram_reserve_soft_mb: 352.0  # Soft VRAM headroom target (~2,950+ VRAM expert slots on 16 GB)
  kv_host_kv: false            # false = fast GDDR7 progressive FP8 K/V (~165 MB @ 32K); true = zero-copy PCIe K/V
  kv_window: 0                 # Optional DuoAttention Sink+Window KV cap (0 = exact DSA; e.g. 16384 bounds KV VRAM)
  kv_sink: 64                  # Initial sink tokens preserved during kv_window compaction

core:
  gdp_nvfp4: true              # RHT-128 Blackwell NVFP4 GDP wqkvg + MXFP8 wo (100% Top-1, +850 MiB VRAM)
  dense_fp8: true              # MXFP8 fallback for GDP dense weights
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

### Native CPU Vision (Pixtral ViT — 0 MiB VRAM)

NimbleChonk supports OpenAI `image_url` (`data:image/...;base64,...`) and Anthropic base64 `image` inputs natively on CPU using hardware **AVX-512 BF16 (`vdpbf16ps`)** with an **AVX2 FMA** fallback (`libpng`/`libjpeg`/`libwebp`/BMP), keeping **0 MiB** of GPU VRAM occupied and preserving your full expert slab. To add `vision.safetensors` (~3.3 GB) to an existing `.ncxmodel` bundle without re-downloading the full model:

```bash
python3 tools/ncx_fetch_vision.py --repo synthetic0x/NemoChonk-Nano-95B-A7B-Heretic --out-dir ~/models/heretic-mxfp4.ncxmodel
```

### Opt-in Quantized DFlash2 Speculative Decoding

```bash
nimblechonk serve --dflash /path/to/dflash2-nano --dflash-quant q4 --dflash-k 4 --dflash-block 4 --dflash-miss-gate 2.5
```

---

## License & Attribution

MIT License — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Built on kernels and tiering foundations from [ChonkStream](https://github.com/Straull/ChonkStream), Copyright (c) 2026 Straull (MIT License).
