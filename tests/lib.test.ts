/**
 * Unit tests for the pure helpers in extensions/lib.ts.
 *
 * Covers command parsing, source selection, content extraction, context
 * filtering and the bounded failure log.
 */

import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
	assistantText,
	fallbackNotice,
	keepInModelContext,
	latestVoiceSource,
	logVoiceFailure,
	parseVoiceLastArgs,
	stripOwnMessages,
	voiceSource,
} from "../extensions/lib.js";

// ── assistantText ──────────────────────────────────────────────────

describe("assistantText", () => {
	it("returns a plain string unchanged", () => {
		expect(assistantText("hello")).toBe("hello");
	});

	it("concatenates only the text parts of a content array", () => {
		const content = [
			{ type: "text", text: "first" },
			{ type: "thinking", text: "ignored" },
			{ type: "text", text: "second" },
		];
		expect(assistantText(content)).toBe("first\nsecond");
	});

	it("returns '' for non-string / non-array input", () => {
		expect(assistantText(undefined)).toBe("");
		expect(assistantText(null)).toBe("");
		expect(assistantText(42)).toBe("");
		expect(assistantText({})).toBe("");
		expect(assistantText([])).toBe("");
	});
});

// ── logVoiceFailure (bounded) ──────────────────────────────────────

describe("logVoiceFailure", () => {
	let tmpHome: string;
	const realHome = process.env.HOME;

	beforeEach(async () => {
		tmpHome = await mkdtemp(join(tmpdir(), "pvr-home-"));
		process.env.HOME = tmpHome;
	});

	afterEach(async () => {
		process.env.HOME = realHome;
		await rm(tmpHome, { recursive: true, force: true });
	});

	it("appends a JSON line and never throws", () => {
		expect(() =>
			logVoiceFailure({
				provider: "venice",
				modelId: "gemini-3-flash-preview",
				error: "boom",
				fellBackTo: "minimax/M3",
			}),
		).not.toThrow();
	});

	it("actually writes a parseable JSON line to the log file", async () => {
		logVoiceFailure({
			provider: "venice",
			modelId: "gemini-3-flash-preview",
			error: "boom",
			fellBackTo: "minimax/M3",
		});
		const logPath = join(tmpHome, ".pi", "agent", "voice-reply-failures.jsonl");
		const raw = await readFile(logPath, "utf8");
		const line = raw.trim().split("\n").at(-1)!;
		const parsed = JSON.parse(line);
		expect(parsed).toMatchObject({
			provider: "venice",
			modelId: "gemini-3-flash-preview",
			error: "boom",
			fellBackTo: "minimax/M3",
		});
		expect(typeof parsed.ts).toBe("string");
	});

	it("trims the log when it exceeds the size cap (bounded growth)", async () => {
		const logPath = join(tmpHome, ".pi", "agent", "voice-reply-failures.jsonl");
		// Pre-seed a file over the 256 KB cap with many lines.
		await mkdir(join(tmpHome, ".pi", "agent"), { recursive: true });
		const big = `${JSON.stringify({
			ts: "x",
			provider: "p",
			modelId: "m",
			error: "e",
			fellBackTo: "f",
		})}\n`.repeat(5000);
		await writeFile(logPath, big, "utf8");
		expect(Buffer.byteLength(big)).toBeGreaterThan(256 * 1024);

		logVoiceFailure({
			provider: "z",
			modelId: "marker",
			error: "trim-test",
			fellBackTo: "g",
		});
		const after = await readFile(logPath, "utf8");
		// Trimmed to ≤ ~201 lines (200 kept + the new one) — not the original 5000+1.
		expect(after.trim().split("\n").length).toBeLessThanOrEqual(201);
		expect(after).toContain("marker");
	});
});

// ── fallbackNotice ──────────────────────────────────────

describe("fallbackNotice", () => {
	it("builds the fallback message", () => {
		const msg = fallbackNotice(
			{ provider: "venice", modelId: "gemini-3-flash", error: "429" },
			"minimax/MiniMax-M3",
		);
		expect(msg).toBe(
			"Voice model venice/gemini-3-flash (429) failed; used minimax/MiniMax-M3 instead. Log: ~/.pi/agent/voice-reply-failures.jsonl",
		);
	});
});

// ── parseVoiceLastArgs ─────────────────────────────────────────────

describe("parseVoiceLastArgs", () => {
	it("keeps the original bare-variant behaviour", () => {
		expect(parseVoiceLastArgs("long")).toEqual({ variant: "long" });
		expect(parseVoiceLastArgs("medium")).toEqual({ variant: "medium" });
		expect(parseVoiceLastArgs("med")).toEqual({ variant: "medium" });
		expect(parseVoiceLastArgs("m")).toEqual({ variant: "medium" });
		expect(parseVoiceLastArgs("short")).toEqual({ variant: "short" });
		expect(parseVoiceLastArgs("s")).toEqual({ variant: "short" });
		expect(parseVoiceLastArgs("SHORT")).toEqual({ variant: "short" });
		expect(parseVoiceLastArgs("")).toEqual({ variant: "long" });
	});

	it("allows targeting a Pi entry with or without a variant", () => {
		expect(parseVoiceLastArgs("--entry a1b2c3d4")).toEqual({
			variant: "long",
			entryId: "a1b2c3d4",
		});
		expect(parseVoiceLastArgs("medium --entry a1b2c3d4")).toEqual({
			variant: "medium",
			entryId: "a1b2c3d4",
		});
	});

	it("does not treat malformed targets as unaddressed requests", () => {
		expect(parseVoiceLastArgs("--entry")).toBeNull();
		expect(parseVoiceLastArgs("short --entry reply id")).toBeNull();
		expect(parseVoiceLastArgs('short --match "opening"')).toBeNull();
	});
});

describe("voiceSource", () => {
	const answer = {
		id: "a",
		type: "message",
		message: { role: "assistant", content: "Real reply." },
	};
	const report = {
		id: "b",
		type: "custom_message",
		customType: "note",
		content: "Worker report: fixed.",
		details: { source: "delegate-telegram" },
	};
	const status = { ...report, id: "c", content: "Parent status", details: { source: "delegate" } };

	it("returns the newest textual reply and its ID, skipping tool-only replies", () => {
		const empty = {
			id: "d",
			type: "message",
			message: { role: "assistant", content: [{ type: "toolCall" }] },
		};
		expect(latestVoiceSource([answer, empty])).toEqual({ entryId: "a", text: "Real reply." });
	});

	it("voices worker reports by their own entry ID, but not parent status notes", () => {
		expect(voiceSource(report)).toEqual({ entryId: "b", text: report.content });
		expect(latestVoiceSource([answer, report, status])).toEqual({
			entryId: "b",
			text: report.content,
		});
		expect(voiceSource(status)).toBeUndefined();
	});

	it("reports no source when there is no assistant reply", () => {
		expect(
			latestVoiceSource([
				{ id: "a", type: "message", message: { role: "user", content: "Hello." } },
			]),
		).toBeUndefined();
	});
});

describe("keepInModelContext", () => {
	it("keeps ordinary conversation messages", () => {
		expect(keepInModelContext({ role: "user" })).toBe(true);
		expect(keepInModelContext({ role: "assistant" })).toBe(true);
		expect(keepInModelContext({ role: "toolResult" })).toBe(true);
	});

	it("strips only this extension's own voice-reply message", () => {
		expect(keepInModelContext({ role: "custom", customType: "voice-reply" })).toBe(false);
	});

	it("keeps other extensions' custom messages", () => {
		for (const customType of [
			"vision-proxy-description",
			"delegation-report-reminder",
			"session-recovery",
			"session-recovery-notice",
			"claude-prompt",
			"note",
		]) {
			expect(keepInModelContext({ role: "custom", customType })).toBe(true);
		}
	});
});

describe("stripOwnMessages (context handler)", () => {
	const foreign = [
		{ role: "custom", customType: "vision-proxy-description", content: "a cat" },
		{ role: "custom", customType: "delegation-report-reminder", content: "report back" },
		{ role: "custom", customType: "session-recovery", content: "resume here" },
		{ role: "custom", customType: "note", details: { source: "other" }, content: "n" },
	];

	it("removes voice-reply and leaves every foreign message untouched, in order", () => {
		const user = { role: "user", content: "hi" };
		const own = { role: "custom", customType: "voice-reply", details: { short: "x" } };
		const out = stripOwnMessages([user, foreign[0], own, foreign[1], foreign[2], foreign[3]]);
		expect(out).toEqual([user, ...foreign]);
	});

	it("returns undefined (context untouched) when none of our messages are present", () => {
		expect(stripOwnMessages([{ role: "user" }, ...foreign])).toBeUndefined();
	});
});
