<script lang="ts">
	import { tick } from 'svelte';
	import { fmt } from './api';
	import Copy from './Copy.svelte';
	import Icon from './Icon.svelte';
	let { logs, visible }: { logs: string[]; visible: boolean } = $props();
	let query = $state(''),
		follow = $state(true);
	let filter = $derived(query.toLowerCase().trim());
	let lines = $derived(
		!visible ? [] : filter ? logs.filter((line) => line.toLowerCase().includes(filter)) : logs
	);
	let viewer: HTMLDivElement;
	$effect(() => {
		if (visible && follow && lines.length) {
			tick().then(() => {
				viewer.scrollTop = viewer.scrollHeight;
			});
		}
	});
	function tone(line: string) {
		if (/\b(err(or)?|fail(ed)?|fatal)\b/i.test(line)) return 'var(--rose)';
		if (/\bwarn(ing)?\b/i.test(line)) return 'var(--amber)';
		return 'var(--secondary)';
	}
</script>

<div class="spread page-head">
	<div class="row">
		<h1>Logs</h1>
		<span class="badge">{fmt(lines.length)} lines</span>
	</div>
	<Copy text={lines.join('\n')} label="Copy" title="Copy filtered logs" />
</div>
<section class="panel flush">
	<div class="spread panel-head wrap">
		<div class="filter row">
			<Icon name="search" size={16} />
			<input type="search" aria-label="Filter logs" placeholder="Filter logs…" bind:value={query} />
		</div>
		<button role="switch" aria-checked={follow} onclick={() => (follow = !follow)}>
			Live follow<span class={{ on: follow }}></span>
		</button>
	</div>
	<!-- svelte-ignore a11y_no_noninteractive_tabindex (allow keyboard scrolling of the pane) -->
	<div
		class="viewer scroller mono"
		bind:this={viewer}
		role="region"
		aria-label="Server logs"
		tabindex="0"
	>
		{#each lines as line}
			{const match = $derived(line.match(/^\d\d:\d\d:\d\d(?:\.\d+)?/))}
			<div class="line" style:color={tone(line)}>
				{#if match}<span class="muted">{match[0]}</span>{line.slice(match[0].length)}{:else}{line}{/if}
			</div>
		{:else}<div class="empty">{query ? 'No matching log lines' : 'Waiting for server logs'}</div>{/each}
	</div>
</section>

<style>
	.panel-head {
		border-bottom: 1px solid var(--line);
	}
	.filter {
		position: relative;
		color: var(--muted);
		flex: 1;
		max-width: 440px;
		min-width: 142px;
	}
	.filter :global(svg) {
		position: absolute;
		left: 11px;
	}
	input {
		width: 100%;
		padding-left: 35px;
		font-size: 13px;
		color: var(--text);
	}
	button {
		font-size: 13px;
		gap: 10px;
		white-space: nowrap;
	}
	button span {
		width: 32px;
		height: 18px;
		background: #42464f;
		border-radius: 16px;
		padding: 3px;
	}
	button span:after {
		display: block;
		content: '';
		height: 12px;
		width: 12px;
		border-radius: 50%;
		background: white;
		transition: transform 0.15s;
	}
	button .on {
		background: var(--mint);
	}
	button .on:after {
		transform: translateX(14px);
		background: #101414;
	}
	.viewer {
		height: max(320px, calc(100dvh - var(--header) - 200px));
		background: #101114;
		padding: 14px 0;
		font-size: 13px;
		line-height: 1.9;
	}
	.line {
		padding: 2px var(--pad);
		white-space: pre-wrap;
		overflow-wrap: anywhere;
	}
	.line:hover {
		background: #ffffff06;
	}
</style>
