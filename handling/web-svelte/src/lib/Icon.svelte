<script lang="ts">
	const paths = {
		telemetry: 'M2 12h5l3-9 4 18 3-9h5',
		chat: 'M5 4h14a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-6 4V6a2 2 0 0 1 2-2Z',
		cache: 'm12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5',
		logs: 'M4 4h16a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM6 9l3 3-3 3m6 0h5',
		clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 7v5l3 2',
		down: 'm6 9 6 6 6-6',
		right: 'm9 6 6 6-6 6',
		queue: 'M4 6h16M4 12h12M4 18h8',
		requests: 'M3 7h17m-4-4 4 4-4 4m5 6H4m4 4-4-4 4-4',
		box: 'M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5',
		gpu: 'M2 5h20v12H2zM5 20h10M7.5 8.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 1 0 0-5ZM14 9h5m-5 4h5',
		cpu: 'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3m-6 14v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
		vision: 'M2 12Q12 -3 22 12 12 27 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0Z',
		decode: 'M19 5 5 19M5 7v12h12',
		prefill: 'M5 19 19 5M7 5h12v12',
		peak: 'M2 19 9 6l4 7 3-5 6 11Z',
		refresh: 'M20 4v6h-6m6 0A8.4 8.4 0 1 0 20 16',
		info: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 11v5m0-9v.5',
		memory: 'M2 5h20v12h-8l-2-2-2 2H2zM6 9v3m4-3v3m4-3v3m4-3v3M5 17v3m4-3v3m6-3v3m4-3v3',
		history: 'M3 4v6h6m-6 0a9 9 0 1 1 1 7M12 7v5l3 2',
		copy: 'M10 9h9q2 0 2 2v8q0 2-2 2h-9q-2 0-2-2v-8q0-2 2-2ZM15 5q0-2-2-2H5Q3 3 3 5v9q0 2 2 2',
		check: 'm4 12 5 5L20 6',
		close: 'm6 6 12 12M6 18 18 6',
		search: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6',
		disk: 'M2 14 5 4h14l3 10M2 14h20v6H2ZM6 17h.1m4 0h.1',
		trash: 'M3 6h18m-15 0 1 15h10l1-15M9 6V3h6v3m-5 4v7m4-7v7',
		tokens: 'M9 3 5 21M18 3l-4 18M3 9h18M2 15h18',
		plus: 'M5 12h14M12 5v14',
		send: 'M12 20V4m-7 7 7-7 7 7',
		image:
			'M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2ZM3 18l5-5 4 4 5-6 4 5M10 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 1 1 3 0Z',
		tune: 'M3 7h4m6 0h8M3 17h9m6 0h3M13 7a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM18 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0Z',
		stop: 'M6 6h12v12H6z',
		pause: 'M8 5v14M16 5v14',
		play: 'M6 4v16l13-8Z',
		grid: 'M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z'
	};
	let { name, size = 18 }: { name: keyof typeof paths; size?: number } = $props();
</script>

<svg
	width={size}
	height={size}
	viewBox="0 0 24 24"
	fill={name === 'stop' ? 'currentColor' : 'none'}
	stroke="currentColor"
	stroke-width={name === 'pause' ? 3 : 1.7}
	stroke-linecap="round"
	stroke-linejoin="round"
	aria-hidden="true"
>
	<path d={paths[name]} />
</svg>
