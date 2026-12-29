<script lang="ts">
	import { fmt, modeColor, type RequestStat } from '../api';
	import Icon from '../Icon.svelte';

	let { requests }: { requests: RequestStat[] } = $props();
	let expanded = $state(false);
	let selected = $state('');
	let rows = $derived.by(() => {
		// Request IDs increase across midnight, unlike the wall clock column.
		const id = (r: RequestStat) => Number(r.id?.match(/\d+$/)?.[0] ?? 0);
		const sorted = [...requests].sort((a, b) => id(b) - id(a));
		return expanded ? sorted : sorted.slice(0, 5);
	});
</script>

<section class="panel flush">
	<div class="spread panel-head">
		<h2><Icon name="history" />Recent requests</h2>
		{#if requests.length > 5}
			<button onclick={() => (expanded = !expanded)} aria-expanded={expanded}>
				{expanded ? 'Show less' : 'View all'}<Icon name={expanded ? 'down' : 'right'} size={14} />
			</button>
		{/if}
	</div>
	<div class="scroller">
		<table>
			<thead>
				<tr>
					<th>Time</th><th>Request ID</th><th>Cache mode</th>
					{#each ['Prompt', 'Cached', 'Generated', 'Decode (tok/s)', 'Duration'] as label}<th
							class="numeric"
						>
							{label}
						</th>{/each}
					<th>Finish</th>
				</tr>
			</thead>
			<tbody>
				{#each rows as r}
					<tr>
						<td class="muted">{r.time}</td>
						<td>
							<button
								aria-expanded={selected === r.id}
								onclick={() => (selected = selected === r.id ? '' : r.id)}
							>
								<Icon name={selected === r.id ? 'down' : 'right'} size={13} />{r.id}
							</button><small>{r.time}</small>
						</td>
						<td><span class={'badge ' + modeColor(r.cache_mode)}>{r.cache_mode || '—'}</span></td>
						<td class="numeric">{fmt(r.prompt_tok)}</td><td class="numeric">{fmt(r.cached_tok)}</td>
						<td class="numeric">{fmt(r.gen_tok)}</td><td class="numeric">{fmt(r.decode_tps, 1)}</td>
						<td class="numeric">{fmt(r.duration_s, 2)}s</td><td>{r.finish_reason}</td>
					</tr>
					{#if selected === r.id}
						<tr>
							<td colspan="9" class="muted expanded">
								<div class="extra">
									<span>Prompt {fmt(r.prompt_tok)}</span>
									<span>Cached {fmt(r.cached_tok)}</span>
									<span>Generated {fmt(r.gen_tok)}</span>
									<span>Decode {fmt(r.decode_tps, 1)} tok/s</span>
									<span>Duration {fmt(r.duration_s, 2)}s</span>
									<span>Finish {r.finish_reason}</span>
								</div>
								{r.endpoint} · Prefill {fmt(r.prefill_tps, 1)} tok/s in {fmt(r.prefill_s, 2)}s
							</td>
						</tr>
					{/if}
				{:else}
					<tr><td class="empty" colspan="9">No requests yet</td></tr>
				{/each}
			</tbody>
		</table>
	</div>
</section>

<style>
	.panel-head button {
		color: var(--secondary);
		font-size: 12px;
		gap: 4px;
	}
	button:hover {
		color: white;
	}
	td button {
		font-weight: 400;
		letter-spacing: inherit;
		gap: 4px;
	}
	td:nth-child(8),
	th:nth-child(8) {
		padding-right: clamp(18px, 3vw, 60px);
	}
	small,
	.extra {
		display: none;
	}
	@media (max-width: 700px) {
		th:first-child,
		td:first-child:not(.expanded),
		th:nth-child(n + 4),
		td:nth-child(n + 4) {
			display: none;
		}
		th:nth-child(2),
		td:nth-child(2) {
			padding-left: var(--pad);
			padding-right: 0;
		}
		th:nth-child(3),
		td:nth-child(3) {
			text-align: right;
			padding-right: var(--pad);
			padding-left: 0;
		}
		.expanded {
			white-space: normal;
			font-size: 11px;
			overflow-wrap: anywhere;
		}
		.extra {
			display: grid;
			grid-template-columns: 1fr 1fr;
			gap: 6px;
			color: var(--secondary);
			margin-bottom: 8px;
		}
		small {
			display: block;
			font-size: 11px;
			color: var(--muted);
			padding-left: 17px;
		}
		.badge {
			font-size: 11px;
		}
	}
	@media (max-width: 370px) {
		.badge {
			font-size: 10px;
			padding: 3px 5px;
		}
		td {
			font-size: 11px;
		}
	}
</style>
