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

/**
 * Collapse runs of whitespace. Hints travel from rendered text (which the
 * browser wraps, and which markdown rendering reflows) back to the raw session
 * text, so both sides compare whitespace-normalised strings.
 */
export function normaliseWhitespace(text: string): string {
	return text.replace(/\s+/g, " ").trim();
}

/**
 * Parse the /voice-last argument list — the variant, plus an optional
 * `--match "<hint>"` naming WHICH reply to voice.
 *
 * The hint exists because /voice-last used to always voice the most recent
 * reply. Pressing the Short button on an older message therefore summarised the
 * newest one, and the client (merging variants onto the newest message) showed
 * the text under the newest row — nothing appeared where the button was
 * pressed. The browser now sends the pressed reply's opening words, and echoes
 * the hint back on the emitted variant so the client can merge it onto the same
 * message it was generated from.
 *
 * The variant is read from the text BEFORE --match, so a hint containing the
 * word "short" can't change which tier is generated. Unknown or empty variant →
 * "long" (the original default, so a bare /voice-last still works); an absent
 * or unparsable hint → "" (voice the most recent reply, as before).
 */
export function parseVoiceLastArgs(args: string): { variant: VoiceVariant; match: string } {
	const raw = (args ?? "").trim();
	// Split on the flag itself rather than only on a flag WITH a value, so a
	// trailing `--match` (no hint) still leaves the variant readable.
	const flag = raw.search(/--match\b/);
	const head = (flag >= 0 ? raw.slice(0, flag) : raw).trim().toLowerCase();
	const hint = /--match\s+(?:"([^"]*)"|(\S+))/.exec(raw);
	const match = normaliseWhitespace(hint?.[1] ?? hint?.[2] ?? "");
	const variant: VoiceVariant =
		head === "medium" || head === "med" || head === "m"
			? "medium"
			: head === "short" || head === "s"
				? "short"
				: "long";
	return { variant, match };
}

/** The slice of a session-branch message pickVoiceSource() needs. */
export interface BranchMessageLike {
	role?: string;
	content?: unknown;
	customType?: string;
	details?: unknown;
}

/**
 * Choose the reply text to voice, preferring the message a hint names.
 *
 * `messages` is in session order (including custom worker-report notes).
 * With a hint, the NEWEST assistant message or worker report
 * whose text starts with it wins, and `matched` says whether that happened —
 * the caller echoes it so the client merges the variant onto the same message.
 * Without a hint, or when nothing matches, this is the newest assistant message
 * with text (the original behaviour), with `matched: false`.
 */
export function pickVoiceSource(
	messages: BranchMessageLike[],
	match = "",
): { text: string; matched: boolean } {
	const want = normaliseWhitespace(match).toLowerCase();
	let newest = "";
	for (let i = messages.length - 1; i >= 0; i--) {
		const msg = messages[i];
		if (!msg) continue;
		const workerReport =
			msg.role === "custom" && msg.customType === "note" &&
			(msg.details as { source?: unknown } | undefined)?.source === "delegate-telegram";
		if (msg.role !== "assistant" && !workerReport) continue;
		const text = assistantText(msg.content);
		if (!text.trim()) continue;
		if (!newest) newest = text;
		if (!want) return { text, matched: false };
		if (normaliseWhitespace(text).toLowerCase().startsWith(want)) {
			return { text, matched: true };
		}
	}
	return { text: newest, matched: false };
}

/** The one custom message type this extension emits (display-only). */
export const VOICE_REPLY_MESSAGE_TYPE = "voice-reply";

/**
 * False only for this extension's own display-only `voice-reply` message,
 * which must never enter the model prompt. Every other message, including
 * other extensions' custom messages (vision descriptions, delegation
 * reminders, session recovery, claude-delegate notes), is left untouched.
 */
export function keepInModelContext(message: {
	role?: string;
	customType?: string;
}): boolean {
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
