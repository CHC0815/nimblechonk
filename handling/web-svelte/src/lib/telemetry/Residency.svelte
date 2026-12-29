<script lang="ts">
	import Icon from '../Icon.svelte';
	import { fmt, pct, pad, type Metrics } from '../api';

	let { metrics }: { metrics: Metrics } = $props();
	let t = $derived(metrics.tiers),
		s = $derived(metrics.strata);
	let tiers = $derived([
		{ name: 'VRAM', hits: t.vram_hits, color: 'var(--mint)' },
		{ name: 'RAM', hits: t.ram_hits, color: 'var(--sky)' },
		{ name: 'SSD', hits: t.misses, color: 'var(--amber)' }
	]);
	let total = $derived(tiers.reduce((sum, tier) => sum + tier.hits, 0));
	// The server may group the cells by layer or serialize them in row-major order.
	function byLayer(cells: number[] | number[][]) {
		const flat = cells.flat();
		const stride = flat.length === s.layers ? 1 : s.cols;
		return Array.from({ length: s.layers }, (_, i) =>
			flat.slice(i * stride, (i + 1) * stride).reduce((sum, n) => sum + n, 0)
		);
	}
	let layers = $derived.by(() => {
		if (!s?.layers || !s.per_layer) return [];
		const gpu = byLayer(s.vram),
			ram = byLayer(s.ram);
		return gpu.map((n, i) => [n, ram[i], Math.max(0, s.per_layer - n - ram[i])]);
	});
	let active = $state<number | null>(null);
</script>

<section class="panel stack">
	<div class="spread">
		<h2><Icon name="cache" />Expert residency</h2>
		<span class="muted"><span class="mono">{fmt(t.n_managed)}</span> experts</span>
	</div>
	<div class="hits">
		<h3>Tier hit rate</h3>
		<div class="track">
			{#each tiers as tier}
				{#if tier.hits > 0}<span style:flex={tier.hits} style:background={tier.color}></span>{/if}
			{/each}
		</div>
		<div class="legend row">
			{#each tiers as tier}
				<div class="row" title={fmt(tier.hits) + (tier.name === 'SSD' ? ' misses' : ' hits')}>
					<i style:background={tier.color}></i>{tier.name}
					<span class="mono">{fmt(pct(tier.hits, total), 1)}%</span>
				</div>
			{/each}
		</div>
	</div>
	<div class="distribution">
		<div class="spread">
			<h3>Per-layer residency</h3>
			<span class="muted">{layers.length} layers</span>
		</div>
		<div
			class="layers"
			role="img"
			aria-label="Expert residency by layer, stacked from VRAM through RAM to SSD"
			onpointerleave={() => (active = null)}
		>
			{#each layers as values, i}
				<div
					class={['column', { dim: active !== null && active !== i }]}
					role="presentation"
					onpointerenter={() => (active = i)}
				>
					{#each values as n, j}
						{#if n > 0}<span style:flex={n} style:background={tiers[j].color}></span>{/if}
					{/each}
					{#if (i % Math.ceil(layers.length / 7) === 0 && (i === 0 || i < layers.length - 2)) || i === layers.length - 1}
						<small class="mono">{pad(i)}</small>
					{/if}
				</div>
			{:else}<div class="muted">No layers reported</div>{/each}
			{#if active !== null && layers[active]}
				<div
					class="tooltip mono"
					style:left={active < layers.length / 2 ? 'auto' : '0'}
					style:right={active < layers.length / 2 ? '0' : 'auto'}
				>
					Layer {pad(active)}
					{#each tiers as tier, i}<div class="spread" style:color={tier.color}>
							{tier.name}<span>{fmt(layers[active][i])}</span>
						</div>{/each}
				</div>
			{/if}
		</div>
	</div>
</section>

<style>
	section {
		justify-content: space-between;
		gap: 17px;
		font-size: 12px;
	}
	.track {
		margin: 8px 0;
	}
	.legend {
		gap: clamp(16px, 2.4vw, 45px);
		color: var(--secondary);
	}
	.legend .row {
		gap: 7px;
	}
	i {
		height: 8px;
		width: 8px;
		border-radius: 2px;
	}
	.legend span {
		font-size: 13px;
		color: var(--text);
	}
	.distribution {
		padding-top: 15px;
		border-top: 1px solid var(--line);
	}
	.layers {
		display: flex;
		position: relative;
		margin: 11px -2px 21px;
		height: 61px;
	}
	.column {
		display: flex;
		flex-direction: column-reverse;
		flex: 1;
		position: relative;
		gap: 1px;
		opacity: 0.86;
		padding: 0 2px;
	}
	.column span:first-child {
		border-radius: 0 0 2px 2px;
	}
	.column span:last-of-type {
		border-radius: 2px 2px 0 0;
	}
	.column:hover {
		opacity: 1;
	}
	.column.dim {
		opacity: 0.55;
	}
	small {
		position: absolute;
		top: calc(100% + 7px);
		left: 50%;
		transform: translateX(-50%);
		color: #a7abb5;
		font-size: 11px;
	}
	.tooltip {
		background: var(--bg);
		padding: 9px 13px;
		border: 1px solid #444;
		border-radius: 6px;
		position: absolute;
		bottom: 0;
		pointer-events: none;
	}
	@media (max-width: 1000px) {
		.column {
			padding: 0 1px;
		}
		.legend {
			gap: 14px;
		}
		.legend .row {
			gap: 4px;
		}
		.legend span {
			font-size: 12px;
		}
	}
	@media (max-width: 410px) {
		.legend {
			gap: 9px;
			font-size: 11px;
		}
		.legend span {
			font-size: 11px;
		}
		.muted {
			font-size: 11px;
		}
	}
</style>
