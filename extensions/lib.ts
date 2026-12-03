/**
 * Pure helpers for pi-voice-reply — content extraction and reply selection,
 * split out of index.ts so they can be unit-tested without standing up the
 * pi session machinery (createAgentSession / SessionManager / model calls).
 *
 * The tool/command wiring, model-rewrite orchestration, and emit/defer logic
 * stay in index.ts; only the pure functions live here.
 */

import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
// ── Content extraction ─────────────────────────────────────────────

/**
 * Extract the concatenated text content blocks from a message's content
 * (role-agnostic — works on assistant replies AND user messages, including
 * steered ones whose content is the same [{type:"text",text}] shape).
 */
export function assistantText(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content
		.filter(
			// biome-ignore lint/suspicious/noExplicitAny: content part shape varies
			(c: any) => c && typeof c === "object" && c.type === "text" && typeof c.text === "string",
		)
		.map((c: { text: string }) => c.text)
		.join("\n");
}

// ── Failure log (bounded) ──────────────────────────────────────────

const VOICE_FAILURE_LOG_DIR = () => resolve(process.env.HOME ?? homedir(), ".pi", "agent");
const VOICE_FAILURE_LOG = () => join(VOICE_FAILURE_LOG_DIR(), "voice-reply-failures.jsonl");

/** Soft cap. The log records voice-model fallbacks; one JSON line per event,
 *  so even a very chatty deployment stays small. Trim when it exceeds this. */
const VOICE_FAILURE_LOG_MAX_BYTES = 256 * 1024; // 256 KB

/**
 * Append a voice-model failure to the durable log so the operator can inspect
 * frequency and decide whether to keep VOICE_REWRITE_MODEL.
 * Path: ~/.pi/agent/voice-reply-failures.jsonl (one JSON object per line).
 * Bounded: if the file grows past VOICE_FAILURE_LOG_MAX_BYTES, it's trimmed to
 * its most recent lines so an unattended dotfile can't grow without limit.
 * Best-effort — never throws.
 */
export function logVoiceFailure(entry: {
	provider: string;
	modelId: string;
	error: string;
	fellBackTo: string;
}): void {
	try {
		const logPath = VOICE_FAILURE_LOG();
		try {
			const buf = readFileSync(logPath);
			// Trim to the last ~200 lines if the file has grown large. Synchronous
			// read+rewrite is fine here — the file is tiny and writes are rare.
			if (buf.byteLength > VOICE_FAILURE_LOG_MAX_BYTES) {
				const lines = buf.toString("utf8").split("\n").filter(Boolean);
				writeFileSync(logPath, `${lines.slice(-200).join("\n")}\n`);
			}
		} catch {
			/* file may not exist yet — fine, append creates it */
		}
		mkdirSync(VOICE_FAILURE_LOG_DIR(), { recursive: true });
		appendFileSync(logPath, JSON.stringify({ ts: new Date().toISOString(), ...entry }) + "\n");
	} catch {
		/* best-effort */
	}
}

// ── Fallback reporting ─────────────────────────────────────────────

/** A voice reply whose VOICE_REWRITE_MODEL attempt failed and fell back to the session model. */
export interface VoiceFallback {
	provider: string;
	modelId: string;
	error: string;
}

/**
 * The user-facing notification for a fallback. `sessionLabel` is the
 * human-readable model the voice rewrite fell back to (e.g.
 * "minimax/MiniMax-M3").
 */
export function fallbackNotice(fb: VoiceFallback, sessionLabel: string): string {
	return `Voice model ${fb.provider}/${fb.modelId} (${fb.error}) failed; used ${sessionLabel} instead. Log: ~/.pi/agent/voice-reply-failures.jsonl`;
}

// ── /voice-last targeting ──────────────────────────────────────────

export type VoiceVariant = "long" | "medium" | "short";

/** Parse the variant and optional Pi session entry ID. Invalid targeting never means “latest”. */
export function parseVoiceLastArgs(
	args: string,
): { variant: VoiceVariant; entryId?: string } | null {
	const match = /^(?:(long|medium|med|m|short|s)(?:\s+|$))?(?:--entry\s+([\w-]+))?$/i.exec(
		args.trim(),
	);
	if (!match) return null;
	const tier = match[1]?.toLowerCase();
	const variant =
		tier === "medium" || tier === "med" || tier === "m"
			? "medium"
			: tier === "short" || tier === "s"
				? "short"
				: "long";
	return { variant, ...(match[2] ? { entryId: match[2] } : {}) };
}

/** Both ordinary answers and worker reports have an ID on their persisted entry. */
interface VoiceSourceEntry {
	id: string;
	type: string;
	message?: { role: string; content?: unknown };
	content?: unknown;
	customType?: string;
	details?: unknown;
}

export function voiceSource(
	entry: VoiceSourceEntry,
): { entryId: string; text: string } | undefined {
	let text = "";
	if (entry.type === "message" && entry.message?.role === "assistant") {
		text = assistantText(entry.message.content);
	} else if (
		entry.type === "custom_message" &&
		entry.customType === "note" &&
		(entry.details as { source?: unknown } | undefined)?.source === "delegate-telegram"
	) {
		text = assistantText(entry.content);
	}
	if (text.trim()) return { entryId: entry.id, text };
}

export function latestVoiceSource(
	entries: readonly VoiceSourceEntry[],
): ReturnType<typeof voiceSource> {
	for (let i = entries.length - 1; i >= 0; i--) {
		const source = voiceSource(entries[i]);
		if (source) return source;
	}
}

/** The one custom message type this extension emits (display-only). */
export const VOICE_REPLY_MESSAGE_TYPE = "voice-reply";

/**
 * False only for this extension's own display-only `voice-reply` message,
 * which must never enter the model prompt. Every other message, including
 * other extensions' custom messages (vision descriptions, delegation
 * reminders, session recovery, claude-delegate notes), is left untouched.
 */
export function keepInModelContext(message: { role?: string; customType?: string }): boolean {
	return !(message.role === "custom" && message.customType === VOICE_REPLY_MESSAGE_TYPE);
}

/**
 * The `context` handler's whole job: the messages minus our own voice-reply
 * ones, or `undefined` (leave the context alone) when there is nothing to remove.
 */
export function stripOwnMessages<T extends { role?: string; customType?: string }>(
	messages: T[],
): T[] | undefined {
	const kept = messages.filter(keepInModelContext);
	return kept.length === messages.length ? undefined : kept;
}
