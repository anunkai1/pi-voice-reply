import { afterEach, expect, it, vi } from "vitest";
import voiceReply from "../extensions/index.js";

// Keep the old SDK path mockable as well: these regressions must never open
// real settings, discover project resources or call a provider.
vi.mock("@earendil-works/pi-coding-agent", () => ({
	createAgentSession: async () => ({
		session: { subscribe: () => () => {}, prompt: async () => {}, dispose() {} },
	}),
	DefaultResourceLoader: class {
		async reload() {}
	},
	ModelRuntime: { create: async () => ({}) },
	SessionManager: { inMemory: () => ({}) },
}));

afterEach(() => vi.unstubAllEnvs());

function setup() {
	vi.stubEnv("VOICE_REWRITE_MODEL", "");
	const entries = [
		{
			id: "aa123456",
			type: "message",
			message: { role: "assistant", content: '"Same" opening. Older details.' },
		},
		{
			id: "bb123456",
			type: "message",
			message: { role: "assistant", content: '"Same" opening. Newer details.' },
		},
	];
	let handler;
	const sendMessage = vi.fn();
	voiceReply({
		on() {},
		registerCommand(_name, cmd) {
			handler = cmd.handler;
		},
		sendMessage,
	});
	let generation = 0;
	const refresh = vi.fn(async () => {
		generation++;
	});
	const streamSimple = vi.fn(() => ({
		result: async () => ({
			stopReason: "stop",
			content: [{ type: "text", text: `Spoken ${generation}` }],
		}),
	}));
	const ui = { notify: vi.fn(), setStatus: vi.fn() };
	const model = { provider: "fixture", id: "model" };
	const ctx = {
		model,
		modelRegistry: {
			refresh,
			streamSimple,
			find: () => ({ ...model, generation }),
			hasConfiguredAuth: () => true,
		},
		// The older answer belongs to a sibling branch; addressed requests use
		// the exact entry even when it isn't on the current branch.
		sessionManager: {
			getBranch: () => entries.slice(1),
			getEntry: (id) => entries.find((e) => e.id === id),
		},
		ui,
	};
	return { run: (args) => handler(args, ctx), sendMessage, refresh, streamSimple, ui };
}

it("rewrites the exact quoted answer and persists its entry ID, not its opening words", async () => {
	const { run, sendMessage, streamSimple } = setup();
	await run("short --entry aa123456");
	expect(streamSimple).toHaveBeenCalledWith(
		expect.anything(),
		expect.objectContaining({
			messages: [expect.objectContaining({ content: expect.stringContaining("Older details.") })],
		}),
		expect.anything(),
	);
	expect(sendMessage).toHaveBeenCalledWith(
		expect.objectContaining({
			customType: "voice-reply",
			details: { entryId: "aa123456", short: "Spoken 1" },
		}),
		{ triggerTurn: false },
	);
});

it("does not persist partial output from a failed or aborted provider call", async () => {
	const { run, sendMessage, streamSimple, ui } = setup();
	const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
	try {
		streamSimple.mockReturnValueOnce({
			result: async () => ({
				stopReason: "aborted",
				errorMessage: "Fixture stopped",
				content: [{ type: "text", text: "partial" }],
			}),
		});
		await run("short --entry aa123456");
		expect(sendMessage).not.toHaveBeenCalled();
		expect(ui.notify).toHaveBeenCalledWith("Voice reply: Fixture stopped.", "warning");
	} finally {
		warn.mockRestore();
	}
});

it.each([
	"short --entry absent",
	"short --entry",
	'short --match "Same"',
])("rejects %s instead of voicing the latest answer", async (args) => {
	const { run, sendMessage, streamSimple, ui } = setup();
	await run(args);
	expect(ui.setStatus).toHaveBeenCalledWith("voice-reply", "failed");
	expect(ui.notify).toHaveBeenCalledWith(expect.stringMatching(/entry|Usage/), "warning");
	expect(streamSimple).not.toHaveBeenCalled();
	expect(sendMessage).not.toHaveBeenCalled();
});

it("uses the refreshed session registry for each tool-free, standalone rewrite", async () => {
	const { run, refresh, streamSimple, sendMessage } = setup();
	await run("long");
	await run("medium");
	expect(refresh.mock.calls).toEqual([[{ allowNetwork: false }], [{ allowNetwork: false }]]);
	expect(
		streamSimple.mock.calls.map(([model, context, options]) => ({ model, context, options })),
	).toEqual(
		[1, 2].map((generation) => ({
			model: { provider: "fixture", id: "model", generation },
			context: {
				systemPrompt: expect.any(String),
				messages: [expect.objectContaining({ role: "user" })],
			},
			options: { cacheRetention: "none" },
		})),
	);
	expect(sendMessage.mock.calls.map(([message]) => message.details)).toEqual([
		{ long: "Spoken 1", entryId: "bb123456" },
		{ medium: "Spoken 2", entryId: "bb123456" },
	]);
});
