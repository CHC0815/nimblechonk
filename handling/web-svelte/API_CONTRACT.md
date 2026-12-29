# NimbleChonk Local Console API Contract

The static SvelteKit build (`build/`) is served directly from the NimbleChonk C++ HTTP server on `http://127.0.0.1:4001/`. All API calls use relative paths (e.g., `/api/events`, `/v1/chat/completions`).

## 1. Live Telemetry Stream (SSE) & JSON Stats
- `GET /api/events`
  - Content-Type: `text/event-stream`
  - Emits `event: metrics` with JSON payload every `250 ms` while active (`state !== "ready"`) and `1000 ms` while idle.
- JSON snapshot endpoints (all return the exact same complete panel metrics JSON):
  - `GET /api/stats` / `GET /api/stats.json`
  - `GET /api/metrics` / `GET /api/metrics.json`

### Metrics JSON Schema
```json
{
  "state": "ready" | "encoding_image" | "prefilling" | "generating",
  "model": "mistral-5-nano-heretic-mxfp4",
  "device": "NVIDIA GeForce RTX 5070 Ti",
  "gpu_arch": "blackwell (sm_120)",
  "port": 4001,
  "ctx_max": 524288,
  "uptime_s": 1234.5,
  "active_req_id": "chatcmpl-42",
  "queued": 0,
  "live": {
    "decode_tps": 148.2,
    "gen_tokens": 120,
    "gen_s": 0.81,
    "prefill_done": 12000,
    "prefill_total": 32768,
    "prefill_s": 3.8,
    "prefill_tps": 3157.9
  },
  "last": {
    "decode_tps": 152.1,
    "prefill_tps": 3180.0,
    "prompt_tokens": 32768,
    "cached_tokens": 32000,
    "gen_tokens": 256,
    "prefill_s": 0.24,
    "gen_s": 1.68,
    "cache_mode": "msg-continue" | "radix-turn-rewind" | "exact-prefix" | "radix-rewind" | "nvme-msg-continue" | "nvme-radix" | "cold-reset",
    "finish_reason": "stop" | "length" | "tool_calls"
  },
  "best": { "decode_tps": 172.6, "prefill_tps": 3515.0 },
  "totals": {
    "requests": 80,
    "prompt_tokens": 4120000,
    "cached_tokens": 3900000,
    "gen_tokens": 38200,
    "prefill_s": 210.4,
    "gen_s": 320.1,
    "avg_decode_tps": 119.3,
    "cache_hit_pct": 94.66
  },
  "decode_hist": [120.1, 145.3, ...],
  "prefill_hist": [1800.0, 3150.2, ...],
  "requests": [
    {
      "id": "chatcmpl-80",
      "time": "12:04:11",
      "endpoint": "/v1/chat/completions",
      "prompt_tok": 151638,
      "cached_tok": 151449,
      "gen_tok": 508,
      "decode_tps": 114.7,
      "prefill_tps": 980.0,
      "prefill_s": 0.19,
      "duration_s": 4.62,
      "finish_reason": "stop",
      "cache_mode": "msg-continue"
    }
  ],
  "tiers": {
    "n_managed": 14336,
    "vram_slots": 2965,
    "ram_slots": 7987,
    "ssd_slots": 3384,
    "vram_hits": 1234567,
    "ram_hits": 456789,
    "misses": 12345,
    "promotions": 8000,
    "evictions": 7800,
    "pf_used_ready": 3000,
    "pf_used_inflight": 500,
    "ram_arena_gb": 23.39,
    "vram_dense_gb": 5.01,
    "vram_slab_gb": 9.91,
    "kv_gb": 0.42,
    "vram_free_gb": 0.45,
    "vram_total_gb": 16.04,
    "cpu_threads": 10,
    "cpu_kernel": "AVX-512",
    "expfile_active": false,
    "expfile2_active": true,
    "expfile_status": "",
    "expfile2_status": "compact v1"
  },
  "strata": {
    "layers": 28,
    "cols": 16,
    "per_cell": 32,
    "per_layer": 512,
    "vram": [ ... ],
    "ram": [ ... ],
    "heat": [ ... ]
  },
  "cache": {
    "live_tokens": 152145,
    "max_ctx": 524288,
    "last_mode": "msg-continue",
    "trie_nodes": 12,
    "disk_entries": 4,
    "disk_used_mb": 2100.5,
    "disk_max_gb": 8.0,
    "disk_hits": 4,
    "checkpoints": [
      { "pos": 6041, "hits": 3, "label": "root", "mb": 30.2 }
    ]
  },
  "vision": {
    "enabled": true,
    "kernel": "AVX-512 BF16",
    "threads": 10,
    "layers": 30,
    "live_layer": 0,
    "cache_entries": 1,
    "encoded_total": 2,
    "last_ms": 16213.0
  },
  "guardrails": {
    "ram_limit_gib": 26.4,
    "ram_hard_gib": 3.0,
    "ram_soft_gib": 4.0,
    "ram_avail_gib": 4.76,
    "vram_hard_mb": 300.0,
    "vram_soft_mb": 352.0,
    "cpu_hard_pct": 90,
    "cpu_soft_pct": 80,
    "phys_cores_used": 10,
    "phys_cores_total": 12
  },
  "logs": ["12:04:11  [chatcmpl-80] ..."]
}
```

## 2. Cache Control Endpoints
- `POST /api/cache/spill` -> `{ "ok": true, "note": "...", "disk_entries": 4, "disk_used_mb": 2100 }`
- `POST /api/cache/clear` -> `{ "ok": true, "live_tokens": 0, "checkpoints": 0 }`

## 3. OpenAI-Compatible Inference & Tokenizer Endpoints
- `GET /v1/models` -> `{ "object": "list", "data": [{ "id": "...", "max_context_length": 524288, "vision": true }] }`
- `POST /v1/tokenize` -> body `{ "text": "..." }` or `{ "messages": [...] }` -> `{ "model": "...", "token_count": 42, "max_context_length": 524288 }`
- `POST /v1/chat/completions`
  - Supports `stream: true`, `stream_options: { "include_usage": true }`, `reasoning_effort: "low" | "high" | "max"`, `temperature`, `top_p`, `min_p`, `max_tokens`, `stop`.
  - Supports multimodal user messages via OpenAI content arrays:
    `[{ "type": "image_url", "image_url": { "url": "data:image/png;base64,..." } }, { "type": "text", "text": "..." }]`
  - SSE stream emits comments `: prefilling <done>/<total>` (or vision layer progress), `data: {"choices":[{"delta":{"reasoning_content":"...","content":"...","tool_calls":[...]}}]}` and `data: [DONE]`.
- `GET /health` -> `{ "status": "ok", "state": "ready", "model": "...", "vision": true, ... }`
