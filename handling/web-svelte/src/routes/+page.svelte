<script lang="ts">
	import { onMount } from 'svelte';
	import '$lib/app.css';
	import { Connection } from '$lib/connection.svelte';
	import { sample } from '$lib/sample';
	import Icon from '$lib/Icon.svelte';
	import Telemetry from '$lib/telemetry/Telemetry.svelte';
	import Chat from '$lib/chat/Chat.svelte';
	import Cache from '$lib/Cache.svelte';
	import Logs from '$lib/Logs.svelte';

	const views = { telemetry: 'Telemetry', chat: 'Chat', cache: 'Cache', logs: 'Logs' } as const;
	const ids = Object.keys(views) as (keyof typeof views)[];
	let view = $state<keyof typeof views>('telemetry');
	const connection = new Connection();
	let metrics = $derived(connection.data ?? sample);
	let menu = $state(false);
	let controls: HTMLDivElement;
	let label = $derived(
		!connection.data
			? 'Sample data'
			: {
					stream: 'Live',
					poll: 'Polling',
					connecting: 'Connecting',
					offline: 'Disconnected'
				}[connection.mode]
	);

	function navigate() {
		view = ids.find((id) => location.hash === '#' + id) ?? 'telemetry';
		window.scrollTo(0, 0);
	}
	onMount(() => {
		navigate();
		return connection.start();
	});
</script>

<svelte:head><title>{views[view]} · NimbleChonk</title></svelte:head>
<svelte:window
	onhashchange={navigate}
	onpointerdown={(e) => {
		if (!controls.contains(e.target as Node)) menu = false;
	}}
	onkeydown={(e) => {
		if (e.key === 'Escape') menu = false;
	}}
/>
<header>
	<div class="shell top">
		<a class="brand row" href="#telemetry">
			<img src="/nimblechonk-icon.png" width="34" height="26" alt="NimbleChonk" />NimbleChonk
		</a>
		<nav aria-label="Workspace">
			{#each ids as id}
				<a href={'#' + id} aria-current={view === id ? 'page' : undefined}>
					<Icon name={id} size={17} />{views[id]}
				</a>
			{/each}
		</nav>
		<div class="connection" bind:this={controls}>
			<button class="status" aria-expanded={menu} onclick={() => (menu = !menu)}>
				<span class="dot" style:color={connection.online ? 'var(--mint)' : 'var(--amber)'}></span>
				{label}<Icon name="down" size={14} />
			</button>
			{#if menu}
				<div class="popover panel stack">
					<h3>
						{connection.online
							? connection.mode === 'poll'
								? 'Metrics polling'
								: 'Event stream connected'
							: connection.mode === 'connecting'
								? 'Connecting to engine…'
								: 'Engine disconnected'}
					</h3>
					<p class="muted">
						{#if metrics.version}NimbleChonk v{metrics.version} · {/if}
						{connection.data
							? 'Last update at ' + new Date(connection.updated).toLocaleTimeString() + '.'
							: 'Showing a static sample until the local engine connects.'}
						{#if !connection.online}
							Retrying automatically.{/if}
					</p>
					<div class="row">
						<button
							class="button"
							onclick={() => connection.start()}
							disabled={connection.mode === 'connecting'}
						>
							<Icon name="refresh" size={15} />Reconnect
						</button>
						<a class="button" href="/api/stats" target="_blank" rel="noopener">
							<Icon name="tokens" size={15} />JSON
						</a>
					</div>
				</div>
			{/if}
		</div>
	</div>
</header>
<main class="shell">
	{#if view === 'telemetry'}<Telemetry {metrics} />{/if}
	<div hidden={view !== 'chat'}>
		<Chat metrics={connection.online ? connection.data : null} visible={view === 'chat'} />
	</div>
	<div hidden={view !== 'cache'}><Cache {metrics} enabled={connection.online} /></div>
	<div hidden={view !== 'logs'}><Logs logs={metrics.logs ?? []} visible={view === 'logs'} /></div>
</main>

<style>
	.shell {
		width: min(91%, 1440px);
		margin: auto;
	}
	header {
		border-bottom: 1px solid var(--line);
		background: #101114;
	}
	.top {
		height: calc(var(--header) - 1px);
		display: flex;
		align-items: center;
	}
	.brand {
		font-weight: 660;
		font-size: 20px;
		letter-spacing: -0.85px;
		gap: 10px;
	}
	.brand:after {
		content: '';
		height: 24px;
		width: 1px;
		background: #303237;
		margin: 0 27px 0 18px;
	}
	nav {
		height: 100%;
		display: flex;
		gap: 24px;
	}
	nav a {
		display: flex;
		align-items: center;
		gap: 9px;
		color: var(--muted);
		font-weight: 510;
		position: relative;
		padding: 0 6px;
	}
	nav a:hover,
	nav a[aria-current] {
		color: var(--text);
	}
	nav a[aria-current]:after {
		position: absolute;
		content: '';
		height: 2px;
		bottom: -1px;
		left: 0;
		right: 0;
		background: #f1f2f4;
	}
	.connection {
		position: relative;
		margin-left: auto;
	}
	.status {
		font-size: 13px;
		color: var(--secondary);
		padding: 7px 0 7px 10px;
	}
	.status:hover {
		color: white;
	}
	.popover {
		position: absolute;
		z-index: 4;
		right: 0;
		top: calc(100% + 8px);
		width: 260px;
		box-shadow: 0 12px 44px #0008;
		background: var(--raised);
		font-size: 13px;
		gap: 11px;
	}
	main {
		padding: 28px 0 36px;
	}
	@media (max-width: 1100px) {
		.shell {
			width: 94%;
		}
		nav {
			gap: 12px;
		}
		.brand:after {
			margin: 0 16px 0 6px;
		}
	}
	@media (max-width: 800px) {
		.top {
			flex-wrap: wrap;
		}
		.brand {
			height: 57px;
			font-size: 18px;
		}
		.brand img {
			width: 29px;
		}
		.brand:after {
			display: none;
		}
		nav {
			order: 3;
			width: 100%;
			height: 45px;
			justify-content: space-between;
			gap: 0;
		}
		nav a {
			padding: 0 4px;
			gap: 6px;
			font-size: 13px;
		}
		main {
			padding: 20px 0;
		}
		.shell {
			width: calc(100% - 32px);
		}
	}
	@media (max-width: 390px) {
		nav a {
			padding: 0 1px;
			font-size: 12px;
			gap: 4px;
		}
		.status {
			font-size: 12px;
		}
	}
</style>
