<script lang="ts">
	import Icon from './Icon.svelte';
	let { text, label = '', title = 'Copy' }: { text: string; label?: string; title?: string } = $props();
	let status = $state('');
	let timer: number;
	async function copy() {
		try {
			await navigator.clipboard.writeText(text);
			status = 'Copied';
		} catch {
			status = 'Copy failed';
		}
		clearTimeout(timer);
		timer = window.setTimeout(() => (status = ''), 2000);
	}
</script>

<button
	class={label || status ? 'button' : 'icon-button ghost'}
	onclick={copy}
	disabled={!text}
	aria-label={status || title}
	{title}
	aria-live="polite"
>
	<Icon name={status === 'Copied' ? 'check' : 'copy'} size={15} />{status || label}
</button>
