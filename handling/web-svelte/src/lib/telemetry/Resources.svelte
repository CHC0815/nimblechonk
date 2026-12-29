<script lang="ts">
	import { fmt, pct, type Metrics } from '../api';
	import Icon from '../Icon.svelte';
	let { metrics }: { metrics: Metrics } = $props();
	let t = $derived(metrics.tiers),
		g = $derived(metrics.guardrails);
	let vram = $derived([
		['Dense', t.vram_dense_gb, '#d3d6dc'],
		['Slab', t.vram_slab_gb, '#858d9b'],
		['KV', t.kv_gb, '#555f70'],
		['Free', t.vram_free_gb, '#34373f']
	] as const);
	let cpu = $derived(pct(g.phys_cores_used, g.phys_cores_total));
	// Available RAM is measured across the host, independently of the arena ceiling.
	let capacity = $derived(t.ram_arena_gb + g.ram_avail_gib);
	function floorColor(available: number, soft: number, hard: number) {
		return available <= hard ? 'critical' : available <= soft ? 'warn' : '';
	}
	let show = $state(false);
</script>

<section class="panel stack">
	<div class="spread">
		<h2><Icon name="cpu" />Resource usage</h2>
		<button class={{ active: show }} aria-expanded={show} onclick={() => (show = !show)}>
			Guardrails <Icon name="info" size={14} />
		</button>
	</div>
	{#if show}
		<div class="limits">
			<div class="spread"><strong>Available memory floors</strong><span>Soft / Hard</span></div>
			<div class="spread">VRAM <span class="mono">{g.vram_soft_mb} / {g.vram_hard_mb} MB</span></div>
			<div class="spread">
				Host RAM <span class="mono">{g.ram_soft_gib} / {g.ram_hard_gib} GiB</span>
			</div>
			<div class="spread">CPU limit <span class="mono">{g.cpu_soft_pct}% / {g.cpu_hard_pct}%</span></div>
		</div>
	{:else}
		<div class="group">
			<div class="spread">
				<h3>VRAM</h3>
				<div class="mono">
					{fmt(t.vram_total_gb - t.vram_free_gb, 2)} <span>/ {fmt(t.vram_total_gb, 2)} GB</span>
				</div>
			</div>
			<div
				class="track"
				title={'Soft / hard free space floors · ' + g.vram_soft_mb + ' / ' + g.vram_hard_mb + ' MB'}
			>
				{#each vram as [name, n, color]}
					{#if n > 0}<span
							style:background={color}
							style:flex={n}
							title={name + ' · ' + fmt(n, 2) + ' GB'}
						></span>{/if}
				{/each}
				{@render limits(
					100 - pct(g.vram_soft_mb, t.vram_total_gb * 1024),
					100 - pct(g.vram_hard_mb, t.vram_total_gb * 1024)
				)}
			</div>
			<div class="legend row wrap">
				{#each vram as [name, n, color]}
					<div class="row">
						<i style:background={color}></i>{name}
						<span
							class={['mono', name === 'Free' && floorColor(n * 1024, g.vram_soft_mb, g.vram_hard_mb)]}
						>
							{fmt(n, 2)}
						</span>
					</div>
				{/each}
			</div>
		</div>
		<div class="group">
			<div class="spread">
				<h3>Host RAM <span>Arena</span></h3>
				<div class="mono">{fmt(t.ram_arena_gb, 2)} <span>/ {fmt(g.ram_limit_gib, 2)} GiB</span></div>
			</div>
			<div
				class="track"
				title={'Arena allocated · Available ' +
					fmt(g.ram_avail_gib, 2) +
					' GiB · Soft / hard floors ' +
					g.ram_soft_gib +
					' / ' +
					g.ram_hard_gib +
					' GiB'}
			>
				<span style:flex={t.ram_arena_gb}></span>
				<span style:flex={g.ram_avail_gib} style:background="#41454e"></span>
				{@render limits(100 - pct(g.ram_soft_gib, capacity), 100 - pct(g.ram_hard_gib, capacity))}
			</div>
			<div class="legend row wrap">
				<div class="row">
					<i style:background="#41454e"></i>Available
					<span class={['mono', floorColor(g.ram_avail_gib, g.ram_soft_gib, g.ram_hard_gib)]}>
						{fmt(g.ram_avail_gib, 2)} GiB
					</span>
				</div>
				<div class="row">Soft floor <span class="mono">{fmt(g.ram_soft_gib, 1)}</span></div>
				<div class="row">Hard floor <span class="mono">{fmt(g.ram_hard_gib, 1)}</span></div>
			</div>
		</div>
		<div class="group">
			<div class="spread">
				<h3>CPU <span>Physical cores</span></h3>
				<div class={['mono', { warn: cpu >= g.cpu_soft_pct, critical: cpu >= g.cpu_hard_pct }]}>
					{g.phys_cores_used} <span>/ {g.phys_cores_total} cores</span>
				</div>
			</div>
			<div
				class="track cores"
				style:gap={Math.min(2, 100 / g.phys_cores_total) + 'px'}
				title={'Soft / hard limits · ' + g.cpu_soft_pct + '% / ' + g.cpu_hard_pct + '%'}
			>
				{#each Array(g.phys_cores_total) as _, i}<span
						style:flex="1"
						style:background={i < g.phys_cores_used ? '#c1c5cd' : '#33363c'}
					></span>{/each}
				{@render limits(g.cpu_soft_pct, g.cpu_hard_pct)}
			</div>
		</div>
	{/if}
</section>
{#snippet limits(soft: number, hard: number)}
	<b style:left={soft + '%'}></b><b style:left={hard + '%'}></b>
{/snippet}

<style>
	section {
		justify-content: space-between;
		gap: 17px;
	}
	button {
		font-size: 12px;
		color: var(--muted);
		gap: 6px;
	}
	button:hover,
	button.active {
		color: white;
	}
	.group {
		font-size: 13px;
	}
	.group .spread span {
		color: var(--muted);
	}
	h3 span {
		font-size: 12px;
		margin-left: 6px;
		font-weight: 400;
	}
	.track {
		background: #33363c;
		margin-top: 8px;
		position: relative;
		gap: 2px;
	}
	.track b {
		display: block;
		height: 100%;
		width: 2px;
		background: #121317;
		position: absolute;
	}
	.track b + b {
		background: #121317a6;
	}
	.legend {
		font-size: 12px;
		margin-top: 8px;
		gap: 6px 18px;
		color: var(--muted);
	}
	.legend .row {
		gap: 6px;
	}
	.legend i {
		height: 8px;
		width: 8px;
		border-radius: 2px;
	}
	.legend span {
		color: var(--secondary);
	}

	.limits {
		display: grid;
		gap: 19px;
		flex: 1;
		align-content: center;
		min-height: 195px;
		font-size: 13px;
		color: var(--secondary);
	}
	.limits .spread:first-child {
		color: var(--muted);
	}
	.group .warn {
		color: var(--amber);
	}
	.group .critical {
		color: var(--rose);
	}
	@media (max-width: 1080px) {
		.legend {
			gap: 5px 11px;
			font-size: 11px;
		}
	}
	@media (max-width: 450px) {
		.legend {
			gap: 4px 10px;
		}
		.legend .row {
			gap: 4px;
		}
		h3 span {
			display: none;
		}
	}
</style>
