import type { Metrics } from './api';

// A fixed, read-only example for viewing the static console without an engine.
const modes = [
	'msg-continue',
	'radix-turn-rewind',
	'radix-rewind',
	'nvme-msg-continue',
	'cold-reset',
	'exact-prefix',
	'nvme-radix'
];
const decode_hist = [
	112, 115, 110, 120, 118, 129, 132, 123, 128, 119, 112, 116, 117, 110, 127, 131, 137, 133, 139, 148,
	145, 153, 146, 143, 148, 138, 130, 134, 125, 129, 123, 128, 121, 137, 140, 138, 147, 144, 156, 155,
	162, 154, 152, 145, 147, 134, 136, 130, 135, 138, 149, 144, 153, 158, 165, 159, 172.6, 164, 162, 154,
	159, 149, 141, 145, 132, 137, 136, 145, 144, 150, 146, 152.1
];
const prefill_hist = [
	2510, 2620, 2560, 2790, 2670, 2810, 2980, 2950, 3100, 3080, 3170, 3130, 2860, 2910, 2680, 2750, 2820,
	2710, 2900, 2590, 2600, 2310, 2460, 2290, 2360, 2700, 2640, 2720, 3160, 3130, 3230, 3160, 3350, 3460,
	3200, 3290, 3200, 3130, 2710, 2910, 2940, 3010, 2930, 2910, 3000, 2770, 2880, 2750, 2850, 2690, 2770,
	2750, 3090, 2980, 3240, 3300, 3210, 3400, 3370, 3515, 3260, 3180, 3220, 2940, 3080, 2970, 3060, 2880,
	2960, 3120, 3030, 3180
];
const vram = [
	204, 172, 192, 157, 136, 105, 94, 82, 95, 77, 60, 66, 75, 53, 47, 62, 66, 84, 73, 64, 75, 102, 118,
	101, 139, 162, 177, 189
];
const ram = [
	224, 238, 215, 262, 248, 276, 305, 299, 282, 285, 307, 289, 266, 291, 300, 287, 302, 310, 305, 312,
	325, 298, 305, 324, 281, 285, 249, 228
];

export const sample: Metrics = {
	version: '1.2.1',
	state: 'ready',
	model: 'mistral-5-nano-heretic-mxfp4',
	device: 'NVIDIA GeForce RTX 5070 Ti',
	gpu_arch: 'blackwell (sm_120)',
	port: 4001,
	ctx_max: 524288,
	uptime_s: 8434,
	active_req_id: '',
	queued: 0,
	live: {
		decode_tps: 0,
		gen_tokens: 0,
		gen_s: 0,
		prefill_done: 0,
		prefill_total: 0,
		prefill_s: 0,
		prefill_tps: 0
	},
	last: { decode_tps: 152.1, prefill_tps: 3180 },
	best: { decode_tps: 172.6, prefill_tps: 3515 },
	totals: { requests: 80, cache_hit_pct: 94.66 },
	decode_hist,
	prefill_hist,
	requests: modes.map((cache_mode, i) => ({
		id: 'chatcmpl-' + (80 - i),
		time: ['12:04:11', '12:03:52', '12:03:26', '12:02:58', '12:02:17', '12:01:44', '12:01:18'][i],
		endpoint: '/v1/chat/completions',
		prompt_tok: [32768, 24576, 8192, 16384, 4096, 8024, 4096][i],
		cached_tok: [32000, 23764, 8000, 15400, 0, 8024, 4080][i],
		gen_tok: [256, 512, 184, 364, 128, 460, 720][i],
		decode_tps: decode_hist[71 - i],
		prefill_tps: prefill_hist[71 - i],
		prefill_s: 0.24,
		duration_s: [1.92, 3.84, 1.32, 2.93, 2.35, 3.39, 5.28][i],
		finish_reason: i === 1 ? 'length' : 'stop',
		cache_mode
	})),
	tiers: {
		n_managed: 14336,
		vram_slots: 2965,
		ram_slots: 7987,
		ssd_slots: 3384,
		vram_hits: 1234567,
		ram_hits: 456789,
		misses: 62345,
		ram_arena_gb: 23.39,
		vram_dense_gb: 5.01,
		vram_slab_gb: 9.91,
		kv_gb: 0.42,
		vram_free_gb: 0.45,
		vram_total_gb: 16.04,
		cpu_threads: 10,
		cpu_kernel: 'AVX-512'
	},
	strata: { layers: 28, cols: 16, per_cell: 32, per_layer: 512, vram, ram, heat: [] },
	cache: {
		live_tokens: 152145,
		max_ctx: 524288,
		last_mode: 'msg-continue',
		trie_nodes: 12,
		disk_entries: 4,
		disk_used_mb: 2100.5,
		disk_max_gb: 8,
		disk_hits: 4,
		checkpoints: [
			{ label: 'root', pos: 6041, hits: 3, mb: 30.2 },
			{ label: 'turn-1', pos: 32768, hits: 2, mb: 30.2 },
			{ label: 'turn-2', pos: 65536, hits: 1, mb: 30.2 }
		]
	},
	vision: {
		enabled: true,
		kernel: 'AVX-512 BF16',
		threads: 10,
		layers: 30,
		live_layer: 0,
		cache_entries: 1,
		encoded_total: 2,
		last_ms: 16213
	},
	guardrails: {
		ram_limit_gib: 26.4,
		ram_hard_gib: 3,
		ram_soft_gib: 4,
		ram_avail_gib: 4.76,
		vram_hard_mb: 300,
		vram_soft_mb: 352,
		cpu_hard_pct: 90,
		cpu_soft_pct: 80,
		phys_cores_used: 10,
		phys_cores_total: 12
	},
	logs: [
		'09:43:37  [server] Listening on 127.0.0.1:4001',
		'09:43:37  [model] mistral-5-nano-heretic-mxfp4 loaded',
		'09:43:37  [vision] AVX-512 BF16 · 10 threads · 30 layers',
		'12:03:48  [chatcmpl-79] radix-turn-rewind · 23764 tokens cached',
		'12:03:52  [chatcmpl-79] Generated 512 tokens in 3.84s',
		'12:04:09  [chatcmpl-80] POST /v1/chat/completions',
		'12:04:09  [chatcmpl-80] msg-continue · 32000 tokens cached',
		'12:04:11  [chatcmpl-80] Generated 256 tokens · 152.1 tok/s',
		'12:04:11  [engine] Ready'
	]
};
