import { json, type Metrics } from './api';

export class Connection {
	data = $state.raw<Metrics | null>(null);
	mode = $state<'connecting' | 'stream' | 'poll' | 'offline'>('connecting');
	online = $derived(this.mode === 'stream' || this.mode === 'poll');
	updated = $state(0);
	private source?: EventSource;
	private retry?: number;
	private pollTimer?: number;
	private watchdog?: number;
	private pending?: AbortController;
	private backoff = 2000;

	private accept(value: Metrics, mode: 'stream' | 'poll') {
		if (
			!value?.state ||
			!value.tiers ||
			!value.cache ||
			!value.guardrails ||
			!value.live ||
			!value.totals
		)
			throw new Error('Invalid metrics');
		this.data = value;
		this.mode = mode;
		this.updated = Date.now();
	}

	private poll = async () => {
		const controller = (this.pending = new AbortController());
		try {
			const data = await json<Metrics>(
				'/api/metrics',
				undefined,
				AbortSignal.any([controller.signal, AbortSignal.timeout(4000)])
			);
			if (!controller.signal.aborted) this.accept(data, 'poll');
		} catch {
			if (!controller.signal.aborted) this.mode = 'offline';
		}
		if (controller.signal.aborted) return;
		this.pending = undefined;
		this.pollTimer = window.setTimeout(
			this.poll,
			this.online ? (this.data?.state === 'ready' ? 1000 : 250) : 4000
		);
	};

	private fallback = () => {
		this.source?.close();
		clearTimeout(this.watchdog);
		if (!this.pending && !this.pollTimer) void this.poll();
		this.retry = window.setTimeout(this.connect, this.backoff);
		this.backoff = Math.min(30000, this.backoff * 2);
	};

	private stopPoll() {
		clearTimeout(this.pollTimer);
		this.pollTimer = undefined;
		this.pending?.abort();
		this.pending = undefined;
	}

	private connect = () => {
		if (!window.EventSource) return this.fallback();
		const source = (this.source = new EventSource('/api/events'));
		this.watchdog = window.setTimeout(this.fallback, 4500);
		source.onerror = this.fallback;
		source.addEventListener('metrics', (event) => {
			try {
				this.accept(JSON.parse(event.data), 'stream');
				this.stopPoll();
				this.backoff = 2000;
				clearTimeout(this.watchdog);
				this.watchdog = window.setTimeout(this.fallback, 4500);
			} catch {
				this.fallback();
			}
		});
	};

	start = () => {
		this.stop();
		this.mode = 'connecting';
		this.backoff = 2000;
		this.connect();
		return this.stop;
	};

	stop = () => {
		this.source?.close();
		this.stopPoll();
		clearTimeout(this.retry);
		clearTimeout(this.watchdog);
	};
}
