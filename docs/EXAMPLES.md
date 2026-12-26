# Examples

Runnable walks for the `eu-pii` CLI. Install and `fetch-model` are the [60-second quickstart](../README.md#60-second-quickstart). The Art. 9 scan below needs the pinned model: a missing model follows `fail_mode` (`block` or `route_local`) and still writes a receipt.

Commands are `hermes eu-pii ...`. With `plugins.isolation: host`, Hermes skips plugin CLI registration; `python -m eu_pii ...` is the same CLI.

The patient-sentence scan is observed output. Every other transcript, receipt body, advisor row, and vault listing is marked **example output**.

The `test` printer puts `latency_ms` on the verdict line. That figure depends on the machine and is left off the observed block below.

## 1. Chat with an EGN and a diagnosis

```bash
hermes eu-pii test --show-masked --text 'Пациентът Иван Георгиев (ЕГН 8001010008) — диагноза инсулинозависим захарен диабет.'
```

Observed output:

```text
[text] verdict=route_local rule_id=eu_pii.art9_health.detected
  PERSON_NAME start=10 length=13 tier=2
  BG_EGN start=29 length=10 tier=1
  masked=Пациентът [PERSON_1] (ЕГН [EGN_1]) — диагноза [HEALTH_2] [HEALTH_1].
```

`HEALTH_DATA` is GDPR Art. 9. The bundled policy maps it to `route_local` with `rule_id` `eu_pii.art9_health.detected`. The name and the ЕГН are `mask_and_forward`, and the lattice keeps the stricter verdict, so a chat turn does not call the cloud provider. `llm_execution` POSTs the original, unmasked conversation to `local_base_url`. An empty URL, a non-local URL, or a failed POST becomes `block`.

`[PERSON_1]` is the 13-character name at offset 10 (`Иван Георгиев`). `[EGN_1]` is the 10-digit ЕГН at offset 29. Those two are reversible vault entries. The `[HEALTH_*]` tokens are scrub tokens for the Art. 9 span: rehydration leaves them as tokens.

The same sentence inside a tool argument is blocked. A tool call has no local chat endpoint, so `route_local` on `pre_tool_call` is `{"action": "block"}`.

`test` does not append to `receipts.jsonl`. A live chat turn does.

## 2. Rehydrate a local file tool

Default `rehydrate_allowlist_tools` is `[]`. A cloud model that sees `[PERSON_1]` and calls a tool with that token gets the token, not the name. The provider's copy of the turn was already masked.

`file` is an advisor class of `allow`, and `write_file` belongs to that toolset, so the guardrail accepts the name without `--confirm`:

```bash
hermes eu-pii tools allow write_file
```

That writes the list through Hermes config:

```bash
hermes config set plugins.entries.eu-pii.settings.rehydrate_allowlist_tools '["write_file"]'
```

Use a maskable sentence, not a diagnosis. Health data routes the whole chat local and never reaches a cloud tool call. A name-only note is `mask_and_forward`: the wire payload holds placeholders, and the allowlisted local tool receives the raw string.

Example output, cloud tool call as the provider sees it:

```text
write_file {"path": "notes/patient.txt", "content": "Пациентът [PERSON_1]."}
```

Example output, arguments after `pre_tool_call` because `write_file` is allowlisted:

```text
write_file {"path": "notes/patient.txt", "content": "Пациентът Иван Георгиев."}
```

Any tool not on the list keeps the placeholder. `web_search`, `terminal`, and every MCP tool are class `never` and cannot be added. The allowlist matches the Hermes tool name (`write_file`), not the toolset name (`file`).

An allowlisted rehydration is receipted as `allow`: the raw value did go to that local tool. `placeholders` on that receipt is how many `[CLASS_N]` tokens the model put in the call (1 in the example above).

## 3. A secret in tool arguments

Vendor secret shapes (`sk-`, `sk-ant-`, `sk-live-`, GitHub, AWS, Slack, PEM, Bearer, a three-segment JWT) are class `AUTH_SECRET`, action `block`, `rule_id` `eu_pii.secret_key.detected`. They are not masked and forwarded.

```bash
hermes eu-pii test --text 'export OPENAI_API_KEY=sk-live-EXAMPLE-not-a-real-key'
```

Obvious doc-placeholder tokens (`EXAMPLE`, `not-a-real`, `canary`, `placeholder`, `dummy`/`fake`/`sample`, `...`, sequential runs, or six repeated chars) are scrubbed to `[SECRET_N]` and forwarded instead of bricking a turn (`verdict=mask_and_forward`, never in the clear, never rehydrated). A real-looking key keeps the hard block (`verdict=block`, `rule_id=eu_pii.secret_key.detected`):

```text
[text] verdict=mask_and_forward rule_id=eu_pii.secret_key.detected
```

On a real tool call the model does not receive the secret and does not receive a masked copy. `pre_tool_call` returns a block, and the message the model sees is:

```text
eu-pii blocked tool write_file (eu_pii.secret_key.detected).
```

A secret in the user message, rather than in tool arguments, skips the provider and the assistant text is `eu-pii blocked this request (eu_pii.secret_key.detected).` Neither string contains the key. The receipt records `verdict` `block`, `rule_id` `eu_pii.secret_key.detected`, and `entity_classes` `{"AUTH_SECRET": 1}`. It does not record the key. A `[SECRET_1]` scrub token is not a vault entry, so nothing rehydrates it later.

## 4. Reading receipts

```bash
hermes eu-pii receipts --tail 20
hermes eu-pii receipts --tail 20 --verdict route_local
hermes eu-pii receipts --verify
```

`--tail N` prints the last N records (default 20), one JSON object per line. `--verdict` keeps one verdict. `--verify` checks every line against the zero-PII schema and exits non-zero when a line is wrong; the problem names the line and the field, not the payload. `test` does not write receipts. Live hook and middleware decisions do.

Example output (illustrative; the HMAC and id are not from a run):

```json
{"ts":"2026-12-20T12:00:00.000Z","receipt_id":"rcpt_example","rule_id":"eu_pii.art9_health.detected","verdict":"route_local","entity_classes":{"BG_EGN":1,"HEALTH_DATA":1,"PERSON_NAME":1},"payload_sha256":"<hmac hex>","model_rev":"bardsai/eu-pii-anonimization-multilang@ce15d8ff8bf2","policy_version":"eu-pii-default-0.1.0","profile":"default","tool_name":"llm:chat_completions","latency_ms":0,"placeholders":0,"prev_hash":"","record_hash":"<sha256 hex>"}
```

| Field | Meaning |
|---|---|
| `ts` | UTC timestamp of the decision. |
| `receipt_id` | Id of this record. |
| `rule_id` | Rule of the winning verdict. Stable join key for an external crosswalk. |
| `verdict` | `allow`, `mask_and_forward`, `route_local`, `block`, or `observed_aux_bypass`. |
| `entity_classes` | Map of class name to integer count. Every class that fired, not only the winner. |
| `payload_sha256` | HMAC-SHA256 of the canonical outbound payload, keyed with `receipt_hmac.key`. |
| `model_rev` | Pinned model id and short revision. |
| `policy_version` | Policy version string. |
| `profile` | Hermes profile name. |
| `tool_name` | `llm:<api_mode>` or `tool:<tool name>`. |
| `latency_ms` | Scan time for this decision. |
| `placeholders` | Integer, default 0. How many `[CLASS_N]` tokens that tool call carried. `0` on a chat receipt. The tool advisor shows this number as `observed`. |
| `prev_hash` | `record_hash` of the previous record (empty string on the first record). |
| `record_hash` | Unkeyed SHA-256 of `prev_hash` + newline + canonical JSON of all other fields. |

`entity_classes` counts classes. `placeholders` counts tokens in the tool call the model emitted, before allowlisted rehydration. A `write_file` call whose arguments contain `[PERSON_1]` and `[EGN_1]` records `placeholders` 2 and `tool_name` `tool:write_file`.

The file is `<HERMES_HOME>/plugin-data/eu-pii/receipts.jsonl` (directory `0700`, file `0600`). Records have no raw text, no offsets, and no placeholder table. `vault.db` is the at-rest PII store when `persist_vault` is on. Receipts stay zero-PII.

## 5. Durable vault across a restart

The default map is process memory. It is dropped when the process exits, so a resumed transcript's `[PERSON_1]` stays a token. Opt in:

```bash
hermes eu-pii config set persist_vault true
```

which runs:

```bash
hermes config set plugins.entries.eu-pii.settings.persist_vault true
```

On the next mint, `eu-pii` creates `<HERMES_HOME>/plugin-data/eu-pii/vault.db` and `vault.key` (directory `0700`, both files `0600`). Values are Fernet ciphertext. The key file is the Fernet key. Session ids and placeholder tokens are stored so a restart can find the row; the raw value is the ciphertext.

First use of a `session_id` loads that session's rows into the in-memory map. A later turn, including after a process restart, resolves the tokens the vault minted. For the patient sentence, `[PERSON_1]` and `[EGN_1]` resolve. `[HEALTH_1]` and `[HEALTH_2]` stay tokens, because Art. 9 scrub tokens were not stored as reversible values.

Example output of a masked resume after restart, with `rehydrate_responses` still true:

```text
Пациентът Иван Георгиев (ЕГН 8001010008) — диагноза [HEALTH_2] [HEALTH_1].
```

Rows are deleted when:

- Hermes fires `on_session_delete`. That hook runs for delete and for archive, so an archived transcript loses its vault rows.
- Hermes fires `on_session_reset`.
- The session has been idle past the vault TTL (`idle_ttl_s` 3600, the same clock as the in-memory map).
- An operator runs `hermes eu-pii vault purge`, or uses the UI purge button.

`on_session_end` refreshes the idle clock. It does not delete rows. Setting `persist_vault` back to `false` stops reading and writing `vault.db` and leaves the file on disk until purge.

```bash
hermes eu-pii vault list
hermes eu-pii vault purge
```

Example output of `vault list` (values stay masked; this CLI does not print raw values):

```text
session_id=sess_example entries=2 last_used_at=2026-12-20T12:00:00Z
```

If `vault.db` or `vault.key` cannot be opened, decrypted, or written, the process keeps the in-memory map and the gate still masks. The key file is not replaced over an existing database to force a decrypt. A later restart resolves only the rows that load.

## 6. Local UI and the tool advisor

```bash
hermes eu-pii ui --open
hermes eu-pii ui --port N --open
```

The process binds `127.0.0.1` only, for as long as the command runs. `--port` pins the port; omit it and the printed URL shows the port in use. `--open` opens that URL. The URL carries a token minted for this process. A request without the token is rejected. The token is not written to receipts.

Tabs:

| Tab | What it shows |
|---|---|
| Settings | Current `plugins.entries.eu-pii.settings`. A save runs `hermes config set plugins.entries.eu-pii.settings.<key> <value>`. |
| Receipts | Tail of `receipts.jsonl`, including `placeholders`. |
| Vault | Sessions and placeholders. Values are masked until the reveal control. Purge deletes the persisted rows. |
| Tools | Advisor rows: tool, class (`allow`, `never`, or `review`), reason, and `observed` (the receipt `placeholders` count for that tool). |

CLI equivalents:

```bash
hermes eu-pii config show
hermes eu-pii config set fail_mode block
hermes eu-pii vault list
hermes eu-pii vault purge
hermes eu-pii tools
hermes eu-pii tools list
hermes eu-pii tools allow write_file
hermes eu-pii tools allow vision --confirm
hermes eu-pii tools disallow write_file
```

`tools` and `tools list` print the same table. The advisor (`tools_advice.py`) reads the Hermes tool registry for the profile, including plugin toolsets and MCP servers. A tool inherits its toolset class. Curated toolsets:

| Class | Toolsets |
|---|---|
| `allow` | `file`, `skills`, `todo`, `kanban`, `memory`, `session_search`, `clarify`, `whiteboard` |
| `never` | `web`, `browser`, `terminal`, `code_execution`, `image_gen`, `video_gen`, `tts`, `stt`, `x_search`, `connections`, `delegation`, `computer_use`, `gadget`, `google_meet`, `mobile_device`, `monid`, `a2a`, and every MCP tool |
| `review` | `vision`, `cronjob`, `ros2`, any plugin toolset, and anything unknown |

`rehydrate_allowlist_tools` stays default-deny: raw values are restored only for names on that list. `tools allow` and the Tools tab refuse a `never` tool (and an override of `deny`) and do not call `hermes config set`. A `review` tool is written only with `--confirm` or the UI confirm control. `tools disallow` removes a name.

`tool_allowlist_overrides` is a map of tool name to `allow`, `deny`, or `review`. The override replaces the curated class before the guardrail. `deny` is the override spelling of `never`.

```bash
hermes eu-pii config set tool_allowlist_overrides '{"some_local_tool": "review"}'
```

Example output of `hermes eu-pii tools` (the `observed` figures are illustrative):

```text
write_file   allow   toolset file          observed=1
web_search   never   toolset web           observed=0
vision       review  toolset vision        observed=0
mcp:fetch    never   MCP tool              observed=0
```

A direct edit of `config.yaml` does not pass this guardrail. Use `eu-pii tools allow` or the Tools tab so a `never` tool is refused before it is saved.
