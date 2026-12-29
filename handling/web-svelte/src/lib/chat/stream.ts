import { request } from '../api';

export interface Attachment {
	url: string;
	name: string;
}
export interface Turn {
	role: 'user' | 'assistant';
	text: string;
	images?: Attachment[];
	reasoning?: string;
	usage?: number;
	interrupted?: boolean;
}

export function messages(turns: Turn[], system: string) {
	const history = turns
		.filter((t) => t.text || t.images?.length)
		.map((t) => ({
			role: t.role,
			content: t.images?.length
				? [
						...t.images.map(({ url }) => ({ type: 'image_url', image_url: { url } })),
						{ type: 'text', text: t.text }
					]
				: t.text
		}));
	return system.trim() ? [{ role: 'system', content: system }, ...history] : history;
}

interface Chunk {
	choices?: { delta?: { content?: string; reasoning_content?: string }; finish_reason?: string }[];
	usage?: { completion_tokens: number };
	error?: { message?: string } | string;
}

// Keep incomplete UTF-8 sequences and SSE lines across network reads.
export async function streamChat(
	body: object,
	signal: AbortSignal,
	update: (chunk: Chunk) => void,
	progress: (note: string) => void
) {
	const response = await request('/v1/chat/completions', body, signal);
	if (!response.body) throw new Error('The server returned an empty response.');
	const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
	let pending = '',
		data: string[] = [],
		finished = false;
	function dispatch() {
		const payload = data.join('\n').trim();
		data = [];
		if (!payload) return false;
		if (payload === '[DONE]') return true;
		const chunk: Chunk = JSON.parse(payload);
		if (chunk.error)
			throw new Error(typeof chunk.error === 'string' ? chunk.error : chunk.error.message);
		if (chunk.choices?.[0]?.finish_reason) finished = true;
		update(chunk);
		return false;
	}
	function line(value: string) {
		if (value === '') return dispatch();
		if (value.startsWith(':')) progress(value.slice(1).trim());
		if (value.startsWith('data:')) data.push(value.slice(5).trimStart());
		return false;
	}
	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) break;
			pending += value;
			const lines = pending.split(/\r?\n/);
			pending = lines.pop()!;
			for (const entry of lines) if (line(entry)) return;
		}
		if (line(pending) || dispatch() || finished) return;
		throw new Error('The response stream ended unexpectedly.');
	} finally {
		await reader.cancel().catch(() => {});
		reader.releaseLock();
	}
}

export const imageTypes = ['image/png', 'image/jpeg', 'image/webp'];
export function readAttachment(file: File): Promise<Attachment> {
	return new Promise((resolve, reject) => {
		if (!imageTypes.includes(file.type)) return reject(new Error('Choose PNG, JPEG or WebP images.'));
		const reader = new FileReader();
		reader.onerror = () => reject(new Error('Unable to read ' + file.name));
		reader.onload = () => resolve({ url: String(reader.result), name: file.name });
		reader.readAsDataURL(file);
	});
}
