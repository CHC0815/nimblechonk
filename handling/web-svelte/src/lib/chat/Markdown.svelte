<script lang="ts">
	import Copy from '../Copy.svelte';
	let { text }: { text: string } = $props();

	type Block = { type: 'code' | 'text'; body: string; language?: string };
	function parse(source: string) {
		const result: Block[] = [];
		let code = false,
			language = '',
			lines: string[] = [];
		function flush() {
			if (lines.length || code)
				result.push({ type: code ? 'code' : 'text', body: lines.join('\n'), language });
			lines = [];
		}
		for (const line of source.split(/\r?\n/)) {
			if (line.trimStart().startsWith('```')) {
				flush();
				code = !code;
				language = line.trim().slice(3).trim();
			} else lines.push(line);
		}
		flush();
		return result;
	}
</script>

{#snippet inline(line: string)}
	{#each line.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[[^\]]+\]\(https?:\/\/[^\s)]+\))/g) as part, i}
		{#if i % 2 === 0}{part}
		{:else if part.startsWith('`')}<code>{part.slice(1, -1)}</code>
		{:else if part.startsWith('**')}<strong>{part.slice(2, -2)}</strong>
		{:else if part.startsWith('*')}<em>{part.slice(1, -1)}</em>
		{:else}
			{const boundary = $derived(part.indexOf(']('))}
			<a href={part.slice(boundary + 2, -1)} target="_blank" rel="noopener noreferrer">
				{part.slice(1, boundary)}
			</a>
		{/if}
	{/each}
{/snippet}
<div class="markdown">
	{#each parse(text) as block}
		{#if block.type === 'code'}
			<div class="code">
				<div class="spread muted">
					{block.language || 'Code'}<Copy text={block.body} title="Copy code" />
				</div>
				<pre>{block.body}</pre>
			</div>
		{:else}
			{#each block.body.split('\n') as line}
				{#if /^#{1,6} /.test(line)}<h3>{@render inline(line.replace(/^#+ /, ''))}</h3>
				{:else if /^[-*+] /.test(line)}<div class="bullet">{@render inline(line.slice(2))}</div>
				{:else if line.startsWith('> ')}<div class="quote">{@render inline(line.slice(2))}</div>
				{:else if !line}<div class="space"></div>
				{:else}<div>{@render inline(line)}</div>{/if}
			{/each}
		{/if}
	{/each}
</div>

<style>
	.markdown {
		line-height: 1.7;
		color: #e1e3e8;
		overflow-wrap: anywhere;
	}
	h3 {
		font-size: 17px;
		font-weight: 650;
		margin: 10px 0 4px;
	}
	.space {
		height: 0.7em;
	}
	.bullet {
		margin-left: 22px;
		display: list-item;
	}
	.quote {
		padding-left: 12px;
		border-left: 3px solid #4f535b;
		color: var(--secondary);
	}
	a {
		color: var(--sky);
		text-decoration: underline;
	}
	code {
		background: #292b31;
		padding: 2px 5px;
		border-radius: 4px;
		font-size: 0.91em;
	}
	.code {
		background: #0c0d10;
		border: 1px solid var(--line);
		border-radius: 8px;
		margin: 10px 0;
		overflow: hidden;
	}
	.spread {
		background: var(--raised);
		padding: 3px 6px 3px 14px;
		font-size: 12px;
	}
	pre {
		max-width: 100%;
		overflow: auto;
		padding: 14px;
		font-size: 13px;
	}
</style>
