# pi-voice-reply

On-request **spoken-summary voice replies** for the [pi coding agent](https://github.com/earendil-works/pi).

A client asks for one with `/voice-last [long|medium|short]`. The extension asks
the **same model** to rewrite an assistant reply *for listening* and emits the
result as a custom `voice-reply` message that a client (e.g.
[agentchatbox](https://github.com/anunkai1/agentchatbox)) plays or shows as a
speak button.

This extension only produces the **words**. Audio synthesis happens wherever the
client sends the text (agentchatbox POSTs to its `/api/tts` → ZONOS3-Mini). The
extension itself is TTS-engine-agnostic.

## Why

Raw agent replies aren't speech-friendly: tables read cell-by-cell, code blocks
get read aloud, big numbers and emoji get blurted out. Even with a great voice
model, that sounds like someone reading a spreadsheet. This extension fixes the
*words* so the voice model can shine.

It runs inside the pi process because deciding what to say and how to say it is
agent logic — agentchatbox (or any RPC/TUI client) stays a thin transport.

## Install

```bash
pi install /path/to/pi-voice-reply       # local
# or, if published:
pi install git:github.com/anunkai1/pi-voice-reply
```

Then restart pi (or run `/reload`). The extension is global (all sessions).

## Trigger

Only the explicit command: `/voice-last [long|medium|short] [--entry <id>]`
(default `long`). Without `--entry` it voices the newest textual reply on the
current branch. With `--entry`, it voices only that Pi session entry, or warns
if it is missing or has no reply text. AgentChatBox's Voice mode and speak
buttons provide the ID. Worker reports (`note` messages with
`details.source: "delegate-telegram"`) count as replies too. Parent-chat status
notes and other extension notes do not.

## How it works

1. `/voice-last` makes a standalone, tool-free model request with the chosen
   reply's text. It uses Pi's current model registry and request-time auth
   (the session model, or `VOICE_REWRITE_MODEL` if set), without loading project
   resources or starting a second agent session:
   - **Long** — keeps all substance; tables→one-sentence summary; code skipped
     (with a one-phrase description of what it did); numbers/versions verbalized;
     emoji/markdown dropped.
   - **Medium** — a spoken summary of at most 150 words.
   - **Short** — 2-3 sentences: just the conclusion + any essential number.
2. Emit `pi.sendMessage({ customType: "voice-reply", details: { entryId, <variant>: text } }, { triggerTurn: false })`.
   Pi never starts a model turn for it (mid-run it waits until the turn ends).
3. Only this extension's own `voice-reply` messages are stripped from the model's context (`context` event); other extensions' custom messages are left alone, so
   the conversation stays clean. A failed rewrite briefly sets the `voice-reply`
   status to `failed`, so clients can stop waiting without parsing the warning text.

## Why the same model (not a separate small model)?

One auth path, one bill, and quality that tracks the main reply. A big frontier
model writes a much better spoken summary than a small local model. The trade
is latency + cost on triggered turns (one extra LLM call per variant). Set
`VOICE_REWRITE_MODEL="provider/modelId"` to route just the rewrite to a faster
or cheaper model; if that model fails (quota, auth, revoked key), the rewrite
falls back to the session model, shows a warning and logs the failure to
`~/.pi/agent/voice-reply-failures.jsonl`.

## Client integration

Clients recognize the custom message by `role === "custom"` and
`customType === "voice-reply"`, then merge the supplied variant (`details.long`,
`details.medium` or `details.short`) onto the message with Pi entry ID
`details.entryId`. The same ID is saved for replay. AgentChatBox plays the words
through its existing TTS path.

## Development

```bash
npm install
npm test          # pure helpers plus command tests with a fake model registry
```

The pure helpers (content extraction, reply selection, the bounded
failure log) live in [`extensions/lib.ts`](extensions/lib.ts) and are
unit-tested in [`tests/lib.test.ts`](tests/lib.test.ts). The command's entry ID
and standalone rewrite path are tested in [`tests/command.test.mjs`](tests/command.test.mjs)
without external model calls.

## License

MIT.
