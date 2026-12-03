/**
 * pi-voice-reply — on-request spoken-summary voice replies.
 *
 * The client asks for one with `/voice-last [long|medium|short]`. This
 * extension then asks the model to rewrite an assistant reply *for listening*
 * in one of three tiers — a long listenable version, a medium ~150-word
 * summary, or a short 2–3 sentence gist — and emits it as a custom
 * `voice-reply` message. Each variant is generated on demand, so the message
 * carries only the variant just produced; the client merges it onto the
 * assistant message.
 *
 * agentchatbox (or any RPC/TUI client) renders that custom message as
 * Long/Med/Short speak buttons. The actual audio synthesis happens
 * wherever the client sends the text (agentchatbox POSTs to its /api/tts
 * → ZONOS3-Mini); this extension only produces the *words*.
 *
 * Why it lives here (in pi, not in agentchatbox): deciding what to say
 * and how to say it is agent logic. agentchatbox stays a transport layer.
 *
 * Why rewrite via the session model: the user picks one model for the
 * conversation; by default the rewrite reuses that same model (one auth
 * path, one bill). Set VOICE_REWRITE_MODEL="provider/modelId" (e.g.
 * "google/gemini-2.5-flash") to route JUST the spoken rewrite to a faster /
 * cheaper model — paraphrasing a reply for speech rewards speed over heavy
 * reasoning, so a flash model plus thinking disabled turns a ~40s wait into
 * a few seconds. Ignored (falls back to the session model) if the named
 * model isn't in the registry or has no configured auth.
 */

import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import {
	assistantText,
	fallbackNotice,
	latestVoiceSource,
	logVoiceFailure,
	parseVoiceLastArgs,
	stripOwnMessages,
	VOICE_REPLY_MESSAGE_TYPE,
	voiceSource,
} from "./lib.js";

// ── Configuration ──────────────────────────────────────────────────

/**
 * Long variant prompt. Keeps the substance of the reply but renders it as
 * natural spoken prose — tables summarized into a sentence, code skipped
 * (with a one-phrase description of what it did), numbers and versions
 * verbalized, emoji and markdown stripped. This is the "listen to the
 * whole answer" path.
 */
const LONG_PROMPT = [
	"You are preparing an assistant's reply to be read aloud by a text-to-speech system.",
	"The reply is enclosed in quadruple backticks. Rewrite it as natural spoken prose that a person would actually say out loud.",
	"",
	"Rules:",
	"- Keep ALL the substance and detail. Do not drop information.",
	'- Verbalize numbers, versions, and identifiers the way a person would say them (e.g. "version two point one", not "two dot one dot four beta three").',
	'- Replace any table with one sentence describing what it showed ("a table comparing X across Y"), and read the key cells in prose only if they matter.',
	"- Skip code blocks entirely. If a code block's purpose matters to the answer, say what it does in one short phrase instead of reading the code.",
	"- Drop emoji, markdown formatting, sigils, and bare URLs.",
	'- Open with a very short sentence of two to four words (for example "Okay, it\'s done."), so speech can start at once.',
	"- Use short sentences, one idea each; a sentence of twenty words or more should be split.",
	"- Sound like a person explaining, not reading a document.",
	"- Output ONLY the spoken text, nothing else. No preamble, no quotes.",
].join("\n");

/**
 * Medium variant prompt. A spoken summary of at most 150 words — the main
 * points and key conclusions with enough detail to be useful, but tighter
 * than the long variant. Like long/short this is produced for listening,
 * but the client ALSO renders it as readable text below the reply.
 */
const MEDIUM_PROMPT = [
	"You are preparing an assistant's reply to be read aloud by a text-to-speech system.",
	"The reply is enclosed in quadruple backticks. Summarize it in at most 150 words of natural spoken prose.",
	"",
	"Rules:",
	"- Capture the main points and key conclusions with enough detail to be useful.",
	"- Verbalize numbers, versions, and identifiers the way a person would say them.",
	"- Replace any table with one sentence describing what it showed; skip code blocks (say what they do in one short phrase instead of reading the code).",
	"- Drop emoji, markdown formatting, sigils, and bare URLs.",
	'- Open with a very short sentence of two to four words (for example "Okay, it\'s done."), so speech can start at once.',
	"- Use short sentences, one idea each; a sentence of twenty words or more should be split.",
	"- Sound like a person explaining, not reading a document.",
	"- Output ONLY the summary, nothing else. No preamble, no quotes.",
].join("\n");

/**
 * Short variant prompt. 2–3 sentences — just the conclusion plus any
 * essential number. The "give me the gist" path.
 */
const SHORT_PROMPT = [
	"You are preparing an assistant's reply to be read aloud by a text-to-speech system.",
	"The reply is enclosed in quadruple backticks. Summarize it in 2 to 3 sentences of natural spoken prose.",
	"",
	"Rules:",
	"- Capture only the key conclusion and any single essential number.",
	"- No code, no tables, no emoji, no markdown.",
	'- Open with a very short sentence of two to four words (for example "Okay, it\'s done."), so speech can start at once.',
	"- Use short sentences, one idea each; a sentence of twenty words or more should be split.",
	"- Conversational and concise.",
	"- Output ONLY the summary, nothing else. No preamble, no quotes.",
].join("\n");

/**
 * Variant → prompt map. Each spoken tier has its own rewrite prompt.
 * /voice-last <variant> indexes into this.
 */
const VARIANT_PROMPTS = {
	long: LONG_PROMPT,
	medium: MEDIUM_PROMPT,
	short: SHORT_PROMPT,
} as const;

// ── Helpers ────────────────────────────────────────────────────────

/**
 * Resolve the model for a spoken-rewrite pass.
 *
 * Defaults to the session's current model (ctx.model). If VOICE_REWRITE_MODEL
 * is set ("provider/modelId"), prefer that model — but only if it resolves
 * in the registry AND has configured auth; otherwise warn and fall back to
 * the session model rather than failing the rewrite. See the file header
 * for the rationale.
 */
function resolveRewriteModel(
	ctx: ExtensionContext,
	sessionModel: ExtensionContext["model"],
): ExtensionContext["model"] {
	const override = process.env.VOICE_REWRITE_MODEL?.trim();
	if (override) {
		const slash = override.indexOf("/");
		if (slash <= 0 || slash === override.length - 1) {
			console.warn(
				`[pi-voice-reply] VOICE_REWRITE_MODEL must be "provider/modelId"; ignoring "${override}".`,
			);
		} else {
			const provider = override.slice(0, slash);
			const modelId = override.slice(slash + 1);
			const m = ctx.modelRegistry.find(provider, modelId);
			if (m && ctx.modelRegistry.hasConfiguredAuth(m)) return m;
			console.warn(
				`[pi-voice-reply] VOICE_REWRITE_MODEL "${override}" not found or unconfigured; falling back to session model.`,
			);
		}
	}
	return sessionModel;
}

/** Human-readable "provider/modelId" for logs + notifications. */
function modelLabel(m: { provider?: string; modelId?: string; id?: string }): string {
	return `${m.provider ?? "?"}/${m.modelId ?? m.id ?? "?"}`;
}

// logVoiceFailure moved to ./lib.ts (bounded log — trims past 256 KB).

/** Result of a spoken-rewrite pass, including fallback metadata. */
interface RewriteResult {
	text: string | null;
	/** Why the final attempt produced nothing, when the model or API said. */
	error?: string;
	/** Present when the preferred (override) model failed and we fell back. */
	fallback?: { provider: string; modelId: string; error: string };
}

/**
 * Run one rewrite pass with call-time fallback to the session model if the
 * VOICE_REWRITE_MODEL override fails (429 / quota / auth / revoked key).
 *
 * Why call-time: resolveRewriteModel's hasConfiguredAuth only checks that a
 * key EXISTS, not that the quota is alive — free-tier limits are discovered
 * only when the call fails. On failure, retries once with ctx.model (which
 * definitely works — the main reply just used it). Returns the text plus
 * fallback metadata so the caller logs + notifies.
 */
async function rewriteForSpeech(
	ctx: ExtensionContext,
	systemPrompt: string,
	sourceText: string,
): Promise<RewriteResult> {
	// Reuse Pi's registered providers and request-time authentication. Refresh
	// local configuration before selection, without fetching model catalogues.
	await ctx.modelRegistry.refresh({ allowNetwork: false });
	const activeModel = ctx.model;
	const sessionModel =
		activeModel && (ctx.modelRegistry.find(activeModel.provider, activeModel.id) ?? activeModel);
	const preferred = resolveRewriteModel(ctx, sessionModel);

	if (!preferred) {
		console.warn("[pi-voice-reply] no active model; skipping rewrite");
		return { text: null };
	}

	const overrideActive =
		preferred.provider !== sessionModel?.provider || preferred.id !== sessionModel?.id;

	// No override configured, or override == session model: single attempt.
	if (!overrideActive || !sessionModel) {
		try {
			return { text: await runRewriteWithModel(ctx, systemPrompt, sourceText, preferred) };
		} catch (err) {
			console.warn("[pi-voice-reply] rewrite failed (no fallback):", err);
			return { text: null, error: err instanceof Error ? err.message : String(err) };
		}
	}

	// Override configured + differs: try preferred, fall back on any error.
	try {
		const text = await runRewriteWithModel(ctx, systemPrompt, sourceText, preferred);
		if (text) return { text };
		throw new Error("model produced no output");
	} catch (err) {
		const error = err instanceof Error ? err.message : String(err);
		const pm = preferred as { provider?: string; modelId?: string; id?: string };
		const provider = pm.provider ?? "?";
		const modelId = pm.modelId ?? pm.id ?? "?";
		console.warn(
			`[pi-voice-reply] override ${provider}/${modelId} failed (${error}); falling back to session model.`,
		);
		try {
			const text = await runRewriteWithModel(ctx, systemPrompt, sourceText, sessionModel);
			return { text, fallback: { provider, modelId, error } };
		} catch (err2) {
			console.warn("[pi-voice-reply] session-model fallback also failed:", err2);
			return {
				text: null,
				error: err2 instanceof Error ? err2.message : String(err2),
				fallback: { provider, modelId, error },
			};
		}
	}
}

/**
 * If the rewrite fell back to the session model, log it and notify. The
 * notification surfaces in the browser; the log file is the durable record for
 * deciding whether to keep VOICE_REWRITE_MODEL.
 */
function reportFallback(ctx: ExtensionContext, result: RewriteResult): void {
	const fb = result.fallback;
	if (!fb) return;

	const sm = ctx.model as { provider?: string; modelId?: string; id?: string } | undefined;
	const sessionLabel = sm ? modelLabel(sm) : "(session model)";

	logVoiceFailure({
		provider: fb.provider,
		modelId: fb.modelId,
		error: fb.error,
		fellBackTo: sessionLabel,
	});
	ctx.ui?.notify(fallbackNotice(fb, sessionLabel), "warning");
}

/** A standalone, tool-free model call; no agent session or resource loading. */
async function runRewriteWithModel(
	ctx: ExtensionContext,
	systemPrompt: string,
	sourceText: string,
	model: NonNullable<ExtensionContext["model"]>,
) {
	const result = await ctx.modelRegistry
		.streamSimple(
			model,
			{
				systemPrompt,
				messages: [
					{
						role: "user",
						content: `The assistant's reply to rewrite for speech:\n\n\`\`\`\`${sourceText}\n\`\`\`\``,
						timestamp: Date.now(),
					},
				],
			},
			{ cacheRetention: "none" },
		)
		.result();
	if (result.stopReason === "error" || result.stopReason === "aborted") {
		throw new Error(result.errorMessage || `model stopped with ${result.stopReason}`);
	}
	return assistantText(result.content).trim() || null;
}

// ── Extension entry point ──────────────────────────────────────────

export default function (pi: ExtensionAPI) {
	/**
	 * Strip only our own display-only voice-reply messages from the context
	 * before each LLM call. Other extensions' custom messages stay untouched.
	 */
	pi.on("context", async (event) => {
		const messages = stripOwnMessages(event.messages);
		return messages ? { messages } : undefined;
	});

	pi.registerCommand("voice-last", {
		description: "Generate a spoken reply: /voice-last [long|medium|short] [--entry <id>]",
		handler: async (args, ctx) => {
			const request = parseVoiceLastArgs(args);
			const { setStatus, notify } = ctx.ui;
			const fail = (text: string) => {
				setStatus("voice-reply", "failed");
				notify(text, "warning");
			};
			try {
				if (!request) {
					fail("Usage: /voice-last [long|medium|short] [--entry <id>]");
					return;
				}
				const { variant, entryId } = request;
				const entry = entryId ? ctx.sessionManager.getEntry(entryId) : undefined;
				const source = entryId
					? entry && voiceSource(entry)
					: latestVoiceSource(ctx.sessionManager.getBranch());
				if (!source) {
					fail(
						entryId
							? "That session entry has no reply to voice."
							: "No assistant message to voice yet.",
					);
					return;
				}
				setStatus("voice-reply", "preparing voice reply…");
				const result = await rewriteForSpeech(ctx, VARIANT_PROMPTS[variant], source.text);
				reportFallback(ctx, result);
				const text = result.text;
				if (!text) {
					fail(`Voice reply: ${result.error ?? "model produced no output"}.`);
					return;
				}
				pi.sendMessage(
					{
						customType: VOICE_REPLY_MESSAGE_TYPE,
						content: "voice reply ready",
						display: true,
						details: { entryId: source.entryId, [variant]: text },
					},
					{ triggerTurn: false },
				);
			} catch (err) {
				console.warn("[pi-voice-reply] retroactive rewrite failed:", err);
				fail(`Voice reply failed: ${err instanceof Error ? err.message : String(err)}`);
			} finally {
				setStatus("voice-reply", undefined);
			}
		},
	});
}
