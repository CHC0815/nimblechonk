<script lang="ts">
	import { fmt } from '../api';
	import Icon from '../Icon.svelte';

	let {
		kind,
		history,
		value,
		peak
	}: { kind: 'Decode' | 'Prefill'; history: number[]; value: number; peak: number } = $props();
	let decode = $derived(kind === 'Decode');
	let decimals = $derived(decode ? 1 : 0);
	let width = $state(550);
	let height = $state(96);
	let index = $state<number | null>(null);
	let points = $derived.by(() => {
		if (!history.length) return [];
		const min = Math.min(...history),
			max = Math.max(...history);
		const range = Math.max(max - min, max * 0.08, 1);
		return history.map((v, i) => ({
			x: 2 + (width - 8) * (history.length === 1 ? 1 : i / (history.length - 1)),
			y: height * 0.5 - ((v - (min + max) / 2) / range) * height * 0.77
		}));
	});
	let path = $derived(points.map(({ x, y }, i) => (i ? 'L' : 'M') + x + ' ' + y).join(''));
	let hover = $derived(index !== null ? points[index] : null);
</script>

<section class={['panel', decode ? 'mint' : 'sky']}>
	<div class="spread">
		<h2>
			<span class="symbol"><Icon name={decode ? 'decode' : 'prefill'} size={17} /></span>{kind} throughput
		</h2>
		<div class="peak row">
			<Icon name="peak" size={15} />Peak <span class="mono">{fmt(peak, decimals)}</span>
		</div>
	</div>
	<div class="reading"><span class="num">{fmt(value, decimals)}</span> tok/s</div>
	<div
		class="plot"
		bind:clientWidth={width}
		bind:clientHeight={height}
		role="img"
		aria-label={kind + ' history in tokens per second, ' + history.length + ' requests'}
		onpointermove={(e) =>
			(index = Math.max(
				0,
				Math.min(
					history.length - 1,
					Math.round(
						((e.clientX - e.currentTarget.getBoundingClientRect().left - 2) / (width - 8)) *
							(history.length - 1)
					)
				)
			))}
		onpointerleave={() => (index = null)}
	>
		<svg width="100%" height="100%" aria-hidden="true">
			<defs>
				<linearGradient id={kind} x1="0" x2="0" y1="0" y2="1">
					<stop stop-color="currentColor" stop-opacity=".21" />
					<stop offset="1" stop-color="currentColor" stop-opacity=".01" />
				</linearGradient>
			</defs>
			{#each [1, 33, 66, 99] as y}<line
					x2="100%"
					y1={y + '%'}
					y2={y + '%'}
					stroke="#ffffff16"
					stroke-dasharray="3 4"
				/>{/each}
			{#if points.length}
				{const last = $derived(points[points.length - 1])}
				<path d={path + 'V' + height + 'H2Z'} fill={'url(#' + kind + ')'} />
				<path
					d={path}
					fill="none"
					stroke="currentColor"
					stroke-linecap="round"
					stroke-linejoin="round"
					stroke-width="2"
				/>
				<circle cx={last.x} cy={last.y} r="4" fill="currentColor" />
				{#if hover}
					<line x1={hover.x} x2={hover.x} y2={height} stroke="currentColor" opacity=".5" />
					<circle
						cx={hover.x}
						cy={hover.y}
						r="4"
						fill="var(--panel)"
						stroke="currentColor"
						stroke-width="2"
					/>
				{/if}
			{/if}
		</svg>
		{#if hover && index !== null}
			<span class="tip mono" style:left={Math.max(0, Math.min(width - 115, hover.x - 55)) + 'px'}>
				{fmt(history[index], decimals)} tok/s
			</span>
		{:else if !history.length}<span class="waiting">Waiting for requests</span>{/if}
	</div>
</section>

<style>
	section {
		padding-block: 19px 18px;
	}
	.symbol :global(svg) {
		color: var(--tone);
	}
	.symbol {
		width: 26px;
		height: 26px;
		border-radius: 6px;
		background: color-mix(in srgb, var(--tone) 10%, transparent);
		display: grid;
		place-items: center;
		color: var(--tone);
	}
	.peak {
		color: var(--muted);
		font-size: 12px;
		gap: 6px;
	}
	.peak span {
		color: var(--secondary);
		font-size: 13px;
	}
	.reading {
		display: flex;
		align-items: baseline;
		gap: 10px;
		color: var(--muted);
		margin: 9px 0 14px;
		font-size: 15px;
	}
	.num {
		font-size: 38px;
		letter-spacing: -0.065em;
		color: var(--text);
		font-weight: 510;
		line-height: 1.2;
	}
	.plot {
		height: clamp(86px, 7.1vw, 115px);
		color: var(--tone);
		position: relative;
	}
	.tip,
	.waiting {
		position: absolute;
		top: -19px;
		pointer-events: none;
		font-size: 12px;
		padding: 5px 9px;
		border: 1px solid var(--line);
		background: #0d0e11;
		border-radius: 6px;
	}
	.waiting {
		top: 50%;
		left: 50%;
		transform: translate(-50%, -50%);
		color: var(--muted);
		white-space: nowrap;
	}
	@media (max-width: 500px) {
		.peak :global(svg) {
			display: none;
		}
		.peak,
		.peak span {
			font-size: 11px;
		}
		.num {
			font-size: 32px;
		}
		.reading {
			margin: 8px 0;
		}
		.plot {
			height: 75px;
		}
		section {
			padding-block: 15px;
		}
	}
</style>
