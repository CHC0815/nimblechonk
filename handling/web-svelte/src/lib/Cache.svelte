<script lang="ts">
	import { fmt, pct, modeColor, json, errorText, type Metrics } from './api';
	import Icon from './Icon.svelte';
	let { metrics, enabled }: { metrics: Metrics; enabled: boolean } = $props();
	let c = $derived(metrics.cache);
	let pending = $state(''),
		notice = $state(''),
		failed = $state(false);
	let dialog: HTMLDialogElement;
	let input = $state(''),
		loading = $state(false),
		tokenError = $state('');
	type Tokens = { token_count: number; max_context_length: number; model: string };
	let result = $state<Tokens | null>(null);

	async function control(action: 'clear' | 'spill') {
		dialog.close();
		if (!enabled || pending) return;
		pending = action;
		notice = '';
		failed = false;
		try {
			const data = await json<{
				note?: string;
				disk_entries: number;
				disk_used_mb: number;
				live_tokens: number;
				checkpoints: number;
			}>('/api/cache/' + action, {});
			notice =
				data.note ||
				(action === 'spill'
					? `Spilled to NVMe. ${fmt(data.disk_entries)} entries using ${fmt(data.disk_used_mb, 1)} MB.`
					: `Live cache cleared. ${data.live_tokens} tokens and ${data.checkpoints} checkpoints remaining.`);
		} catch (error) {
			notice = errorText(error);
			failed = true;
		} finally {
			pending = '';
		}
	}
	async function tokenize() {
		if (!input || loading) return;
		loading = true;
		tokenError = '';
		result = null;
		try {
			result = await json<Tokens>('/v1/tokenize', { text: input });
		} catch (error) {
			tokenError = errorText(error);
		} finally {
			loading = false;
		}
	}
</script>

<div class="spread wrap page-head">
	<h1>Cache</h1>
	<div class="row wrap">
		<button class="button" disabled={!enabled || !!pending} onclick={() => control('spill')}>
			<Icon name="disk" size={16} />{pending === 'spill' ? 'Spilling…' : 'Spill to NVMe'}
		</button>
		<button class="button danger" disabled={!enabled || !!pending} onclick={() => dialog.showModal()}>
			<Icon name="trash" size={16} />{pending === 'clear' ? 'Clearing…' : 'Clear Live Cache'}
		</button>
	</div>
</div>
<div class="stack">
	{#if !enabled}<p class="muted">Cache controls will be available when the engine connects.</p>{/if}
	{#if notice}<p role="status" class={['feedback', failed ? 'rose' : 'mint']}>{notice}</p>{/if}
	<div class="pair">
		<section class="panel">
			<h2><Icon name="cache" />Radix KV cache</h2>
			{@render meter(c.live_tokens, c.max_ctx, 'tokens', 0)}
			<div class="spread bottom wrap">
				<span>Trie nodes <b class="mono">{fmt(c.trie_nodes)}</b></span>
				{#if c.last_mode}<span
						class={'badge ' + modeColor(c.last_mode)}
						title={c.last_miss_reason || undefined}>{c.last_mode}</span
					>{/if}
			</div>
		</section>
		<section class="panel">
			<h2><Icon name="disk" />NVMe spillover</h2>
			{@render meter(c.disk_used_mb / 1024, c.disk_max_gb, 'GB', 2)}
			<div class="spread bottom wrap">
				<span>Disk entries <b class="mono">{fmt(c.disk_entries)}</b></span>
				<span>Hits <b class="mono">{fmt(c.disk_hits)}</b></span>
			</div>
		</section>
	</div>
	<section class="panel flush">
		<div class="panel-head row">
			<h2><Icon name="memory" />RAM checkpoints</h2>
			<span class="badge">{c.checkpoints?.length ?? 0}</span>
		</div>
		<div class="scroller">
			<table>
				<thead>
					<tr>
						<th>Label</th><th class="numeric">Position</th><th class="numeric">Hits</th><th
							class="numeric"
						>
							Size (MB)
						</th>
					</tr>
				</thead>
				<tbody>
					{#each c.checkpoints ?? [] as cp}
						<tr>
							<td>{cp.label}</td><td class="numeric">{fmt(cp.pos)}</td><td class="numeric">
								{fmt(cp.hits)}
							</td><td class="numeric">{fmt(cp.mb, 1)}</td>
						</tr>
					{:else}<tr><td colspan="4" class="empty">No RAM checkpoints</td></tr>{/each}
				</tbody>
			</table>
		</div>
	</section>
	<form
		class="panel stack"
		onsubmit={(e) => {
			e.preventDefault();
			tokenize();
		}}
	>
		<h2><Icon name="tokens" />Tokenizer inspector</h2>
		<textarea
			bind:value={input}
			readonly={loading}
			oninput={() => {
				result = null;
				tokenError = '';
			}}
			rows="3"
			placeholder="Enter text to count tokens…"
			aria-label="Text to tokenize"></textarea>
		<div class="spread wrap">
			<div role="status" class="feedback">
				{#if result}
					<b class="mono">{fmt(result.token_count)}</b> / {fmt(result.max_context_length)} tokens · {result.model}
				{:else if tokenError}<span style:color="var(--rose)">{tokenError}</span>
				{:else}<span class="muted">{fmt(input.length)} characters</span>{/if}
			</div>
			<button class="button primary" disabled={!input || loading}>
				{loading ? 'Tokenizing…' : 'Tokenize'}
			</button>
		</div>
	</form>
</div>
{#snippet meter(used: number, total: number, unit: string, d: number)}
	<div class="spread wrap meter">
		<div><strong class="mono">{fmt(used, d)}</strong> / {fmt(total)} {unit}</div>
		<span class="mono">{fmt(pct(used, total), 1)}%</span>
	</div>
	<div class="track"><span style:width={pct(used, total) + '%'}></span></div>
{/snippet}
<dialog bind:this={dialog} class="panel" aria-labelledby="clear-title">
	<div class="stack">
		<h2 id="clear-title">Clear live cache?</h2>
		<p class="muted">
			This removes the live context and all RAM checkpoints. This action cannot be undone.
		</p>
		<div class="row">
			<button class="button" onclick={() => dialog.close()}>Cancel</button>
			<button class="button danger" disabled={!enabled} onclick={() => control('clear')}>
				Clear Live Cache
			</button>
		</div>
	</div>
</dialog>

<style>
	.meter,
	.bottom {
		color: var(--muted);
		font-size: 13px;
	}
	.meter {
		margin: 22px 0 12px;
		align-items: baseline;
	}
	.meter strong {
		color: var(--text);
		font-size: 26px;
		font-weight: 520;
		letter-spacing: -0.055em;
	}
	.bottom {
		margin-top: 20px;
		min-height: 26px;
	}
	.bottom b {
		color: var(--text);
		margin-left: 6px;
		font-weight: 500;
	}
	dialog {
		width: min(410px, 92%);
		color: var(--text);
	}
	dialog::backdrop {
		background: #000a;
	}
	dialog .row {
		justify-content: flex-end;
	}
	@media (max-width: 400px) {
		.page-head .row {
			gap: 6px;
		}
		.page-head button {
			font-size: 12px;
			gap: 5px;
			padding: 0 7px;
		}
	}
</style>
