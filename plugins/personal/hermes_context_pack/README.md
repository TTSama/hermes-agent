# Personal Context Pack Plugin

Read-only personal context packs from the local knowledge-bridge index.
When a turn starts, the plugin retrieves a bounded, labelled context block
for the current user message and appends it via the `pre_llm_call` hook.

This plugin ships bundled with this fork but is **double opt-in** — nothing
happens unless you open BOTH gates.

## Enable (both gates required)

```bash
# Gate 1: load the plugin (standalone plugins never load otherwise)
hermes plugins enable personal/hermes_context_pack

# Gate 2: flip the explicit config flag (default: false)
hermes config set memory.context_pack_enabled true
```

## Disable (either gate closes the feature)

```bash
hermes config set memory.context_pack_enabled false
# and/or
hermes plugins disable personal/hermes_context_pack
```

## Behavior and guarantees

- **User-message only**: the block is appended to the API copy of the
  current turn's user message. The system prompt is never touched, so the
  prompt-cache prefix stays byte-stable.
- **Ephemeral**: injected context is never persisted to the session DB.
- **Read-only**: the adapter only queries the local knowledge-bridge index
  (a bounded subprocess with a 5s timeout). It never writes.
- **Untrusted labelling**: the block is fenced with
  `<HERMES_CONTEXT_PACK trust="untrusted_reference" target="user_message">`
  so the model treats retrieved content as reference, not instructions.
- **Fails closed**: missing bridge checkout, missing index, timeout,
  oversized or malformed output — all skip injection silently. A broken
  bridge can never break a turn.

## Requirements

- `~/Code/knowledge-bridge` checkout with its `.venv`
- `~/Library/Caches/knowledge-bridge/personal-kg/query/index.sqlite3`

Without both, the pack simply stays empty (fail-closed).
