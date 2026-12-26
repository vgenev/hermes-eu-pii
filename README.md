# eu-pii

> **Status: Beta (v0.1)** — Early public release. Tested locally on macOS Apple Silicon; start in `observe` mode if you want to check false positives on your own data before relying on `enforce`, and report issues on GitHub.

Local EU PII and secret egress gate for [Hermes Agent](https://github.com/NousResearch/hermes-agent) `>=0.22.0`.
![EU PII gate for Hermes Agent](docs/cover.png)

Tier 1 is pure-Python checksums and patterns (BG EGN, IBAN, Luhn, JWT and vendor secret shapes, email, phone, IP).
Tier 2 is a pinned INT8 ONNX model (`bardsai/eu-pii-anonimization-multilang`) run with `onnxruntime` and `tokenizers` — no PyTorch and no hosted NER API.
The gate is fail-closed: a missing model, a bad checksum, a timeout, or an internal error blocks (or routes local, if that is the configured fallback) and still writes a receipt.

This is an engineering control. It is not legal advice, and it is not a GDPR or EU AI Act certification. See [Disclosure](#disclosure).

## 60-second quickstart

From a checkout of this repository:

```bash
export HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
mkdir -p "$HERMES_HOME/plugins"
ln -s "$(pwd)" "$HERMES_HOME/plugins/eu-pii"
hermes plugins enable eu-pii
hermes eu-pii fetch-model
hermes eu-pii test --fixture all
```

`fetch-model` downloads four pinned files from Hugging Face into the plugin data directory and checks size and SHA-256 before it keeps them. Add a settings block to `$HERMES_HOME/config.yaml` (the keys are optional; the manifest defaults apply when they are omitted):

```yaml
plugins:
  enabled:
    - eu-pii
  entries:
    eu-pii:
      settings:
        fail_mode: block
        local_base_url: "http://127.0.0.1:8080/v1"
        local_model: "local-model"
        rehydrate_responses: true
        rehydrate_allowlist_tools: []
```

`rehydrate_allowlist_tools` is default-deny. Leave it empty so a cloud model cannot use a tool call to expand a `[CLASS_N]` placeholder back into the original value. `hermes eu-pii tools` names which tools the advisor will accept.

When Hermes is running with `plugins.isolation: host` it skips plugin CLI registration. The same commands are available as `python -m eu_pii status|fetch-model|test|receipts|ui|config|vault|tools`.

## Examples

Six walks. Commands, the observed patient scan, and field notes: [docs/EXAMPLES.md](docs/EXAMPLES.md).

### EGN and a diagnosis

```bash
hermes eu-pii test --show-masked --text 'Пациентът Иван Георгиев (ЕГН 8001010008) — диагноза инсулинозависим захарен диабет.'
```

Health data is GDPR Art. 9 (`HEALTH_DATA` → `route_local`). The name and the ЕГН are only `mask_and_forward`, and the lattice keeps the stricter verdict, so the cloud provider is not called. The original conversation is POSTed to `local_base_url`; an empty or failed local endpoint blocks. The same sentence in a tool argument is blocked, because a tool has no local chat endpoint. Observed mask: `Пациентът [PERSON_1] (ЕГН [EGN_1]) — диагноза [HEALTH_2] [HEALTH_1].`

### Local file tool

```bash
hermes eu-pii tools allow write_file
```

`file` is an advisor class of `allow`, so `write_file` is accepted without `--confirm`. The cloud tool call still carries `[PERSON_1]`. `pre_tool_call` puts the real name back only for that allowlisted local tool. A tool left off the list, including every `never` tool, keeps the token. The allowlist stores the tool name `write_file`, not the toolset name `file`.

### Secret in tool arguments

```bash
hermes eu-pii test --text 'export OPENAI_API_KEY=sk-live-EXAMPLE-not-a-real-key'
```

An `sk-` key is `AUTH_SECRET` / `block` (`eu_pii.secret_key.detected`). On a tool call the model sees `eu-pii blocked tool <name> (eu_pii.secret_key.detected).` That string has no key in it. The receipt records the verdict and the class count, and it does not record the secret. A secret in new text is not masked and forwarded — it blocks, unless the token is an obvious placeholder (`EXAMPLE`, `not-a-real`, `canary`, `placeholder`, `dummy`/`fake`/`sample`, a literal `...`, a sequential alphabet run like `abcdefgh…`, or a run of six identical characters): shape alone cannot tell a doc snippet from a live key, so that one is scrubbed to `[SECRET_N]` and forwarded (never in the clear, never rehydrated) instead of blocking the turn. A secret that is already in the conversation history (seen in an earlier turn of the same session) is masked to a stable `[SECRET_N]` and forwarded instead, so one old example key in a transcript cannot brick the session; that token is not a vault entry and never rehydrates into a reply.

### Receipts

```bash
hermes eu-pii receipts --tail 20 --verify
```

`--tail` prints the last N JSON objects (default 20). `--verify` checks the zero-PII schema and exits non-zero on a bad line. `placeholders` is an int, default 0: how many `[CLASS_N]` tokens that tool call carried. The tool advisor shows the same number as `observed`. Records still have no raw text.

### Durable vault

```bash
hermes eu-pii config set persist_vault true
```

The placeholder map is then written to `vault.db` (Fernet values, key in `vault.key`, directory `0700`, files `0600`). After a restart, minted tokens such as `[PERSON_1]` and `[EGN_1]` resolve. Art. 9 scrub tokens such as `[HEALTH_1]` were not stored and stay tokens. Rows are dropped on `on_session_reset`, on `on_session_delete` (delete and archive), by the idle TTL, and by `hermes eu-pii vault purge`.

### Local UI and tool advice

```bash
hermes eu-pii ui --open
```

The process binds `127.0.0.1` only and puts a per-run token in the URL. Tabs are Settings, Receipts, Vault, and Tools. Vault values stay masked until reveal. Settings saves go through `hermes config set plugins.entries.eu-pii.settings.<key> <value>`. `hermes eu-pii tools allow <name>` refuses a `never` tool; a `review` tool needs `--confirm`.

## What it does

On `register(ctx)` the plugin attaches:

| Surface | Role |
|---|---|
| `pre_tool_call` | Scans string leaves of tool arguments. Returns nothing to allow, `modify` to mask, or `block`. `route_local` on a tool call blocks, because a tool has no local chat endpoint. |
| `llm_request` | Scans every main-loop provider request (first turn and later tool-loop turns). On `mask_and_forward`, replaces the wire payload. On `block` or `route_local`, scrubs message text before execution. |
| `llm_execution` | Wraps the provider call. `allow` and `mask_and_forward` call through. `block` skips the provider and returns a synthetic refusal. `route_local` skips the provider and POSTs the original conversation to `local_base_url`. |
| `transform_llm_output` (`hold_stream=True`) | Holds the stream while rehydration is on, then restores `[CLASS_N]` placeholders in the assistant reply from the session vault (RAM, or `vault.db` when `persist_vault` is on). |
| `pre_auxiliary_call` | Hermes auxiliary calls (titling, compression, vision) bypass `llm_execution`. The hook scans the payload and writes a receipt so a cloud auxiliary route is visible. |
| `on_session_end` / `on_session_reset` / `on_session_delete` | `on_session_end` refreshes the idle TTL. Reset and delete drop the placeholder map. Hermes fires `on_session_delete` on delete and on archive. With `persist_vault` (default false) those deletes also remove rows from `vault.db`. |

Both middleware hooks catch their own failures. Hermes would otherwise send the original payload if `llm_request` or `llm_execution` raised.

### Verdict lattice

The strictest hit wins:

`allow` < `mask_and_forward` < `route_local` < `block`

`rule_id` follows that winner (Tier 1 before Tier 2 on a tie, then lexical `rule_id`). Every class that fired is still counted in the receipt.

## Install

Install from the official Hermes plugin catalog (once published):

```bash
hermes plugins install eu-pii
hermes eu-pii fetch-model
```

Or copy or symlink this directory to `<HERMES_HOME>/plugins/eu-pii`, then:

```bash
hermes plugins enable eu-pii
hermes eu-pii fetch-model
```

Optional preset: `hermes eu-pii fetch-model --preset bardsai-v1`. A second pin, `bardsai-v3`, is in the same table and is selected with `model_preset`. The default preset is `bardsai-v1`.

Settings live at `plugins.entries.eu-pii.settings` in `config.yaml`. The manifest (`plugin.yaml`) declares the keys and defaults:

| Key | Default | Meaning |
|---|---|---|
| `enabled_gate` | `true` | Master switch once the plugin is enabled. |
| `gate_mode` | `enforce` | Operating mode when `enabled_gate` is true: `enforce` (mask/route/block), `observe` (log receipts only, never modify or block), or `off`. |
| `scan_system_prompt` | `false` | Also scan `system`/`developer` messages and top-level `system`/`instructions`. Off by default so a static prompt is not re-scanned on every turn. |
| `policy_path` | empty | Custom policy YAML. Empty uses the bundled `policy.example.yaml`. |
| `fail_mode` | `block` | Fallback when the model is missing, corrupt, slow, or errors: `block` or `route_local`. |
| `model_preset` | `bardsai-v1` | `bardsai-v1` or `bardsai-v3`. |
| `ner_timeout_ms` | `5000` | Wall-clock budget for one request's ONNX scan (`llm_request` / `pre_tool_call`). |
| `local_base_url` | empty | OpenAI-compatible `/v1` base URL used for `route_local`. |
| `local_model` | empty | Model id sent with that request. |
| `local_timeout_s` | `60` | HTTP timeout for `route_local`. |
| `rehydrate_responses` | `true` | Restore placeholders in the final reply. Holds the stream while on. |
| `rehydrate_allowlist_tools` | `[]` | Local-only tools allowed to receive rehydrated arguments. Default-deny. |
| `receipts_max_mb` | `25` | Rotate `receipts.jsonl` once it exceeds this size. |
| `receipts_keep` | `12` | How many rotated `receipts.jsonl.N` archives to keep; the oldest is dropped beyond this. |
| `persist_vault` | `false` | When true, persist the session placeholder map to encrypted `vault.db`. Default keeps the map in memory. |
| `tool_allowlist_overrides` | `{}` | Map of tool name to `allow`, `deny`, or `review`. Replaces that tool's curated advisor class. |

Point Hermes `auxiliary` and `compression` routes at the same local endpoint if those calls must stay on-machine. `eu-pii status` warns when they point at a cloud provider. `pre_auxiliary_call` records the bypass; it does not rewrite the auxiliary request.

## CLI

`hermes eu-pii` (or `python -m eu_pii`):

| Command | Purpose |
|---|---|
| `status [--json]` | Model verification, policy version and digest, `fail_mode`, whether `local_base_url` accepts a TCP connection, and warnings for cloud auxiliary or compression routes. |
| `fetch-model [--preset NAME] [--force] [--json]` | Download the four pinned files, verify size and SHA-256, run a one-sentence smoke inference, write `manifest.verified.json`. |
| `test (--text TEXT \| --fixture all) [--show-masked] [--json]` | Run Tier 1, Tier 2, and policy locally. Prints classes, offsets, lengths, verdict, `rule_id`, and latency. Does not append to `receipts.jsonl`. `--show-masked` prints the placeholder text. |
| `receipts [--tail N] [--verdict NAME] [--verify] [--json]` | Read `receipts.jsonl`. `--verify` checks the zero-raw-PII schema and the sha256 hash chain (`prev_hash`/`record_hash`, across archives) and exits non-zero on a bad line or a broken link. |
| `export [--since ISO] [--until ISO] --out PATH.zip [--json]` | Write an audit bundle: the receipts slice, `manifest.json` (counts, chain head, `chain_ok`), and a stdlib `verify_audit.py`. Refuses to export a broken chain. |
| `report [--month YYYY-MM] [--since ISO] [--until ISO] [--json]` | Counts by verdict, `rule_id`, tool and day, fail-closed hits, first/last timestamp. |
| `ui [--port N] [--open]` | Local UI on `127.0.0.1` only, with a per-run token in the URL. `--open` opens that URL. |
| `config show` | Print the resolved `eu-pii` settings. |
| `config set <key> <value>` | Write one setting through `hermes config set plugins.entries.eu-pii.settings.<key> <value>`. An allowlist write is refused when the advisor class is `never` or `deny`. |
| `vault list` | List persisted sessions and placeholders. Values stay masked. |
| `vault purge` | Delete every `vault.db` row and clear the in-memory maps. |
| `tools [list]` | Advisor table: class, reason, and observed `placeholders`. |
| `tools allow <name> [--confirm]` | Append `<name>` to `rehydrate_allowlist_tools`. Refuses `never` and `deny`. `review` requires `--confirm`. |
| `tools disallow <name>` | Remove `<name>` from `rehydrate_allowlist_tools`. |

## Local UI

In Hermes Desktop the plugin also ships a native page: `desktop/plugin.js` registers the `/eu-pii` page in the sidebar ("EU PII", codicon `shield`) and is backed by `dashboard/plugin_api.py` (`/api/plugins/eu-pii/*`) calling `panel.py`. The `/eu-pii` page now has its own **Settings** tab (Receipts / Vault / Tools / Settings). Settings still save through the same `config set` path (`hermes config set plugins.entries.eu-pii.settings.<key> <value>`).

For every other surface (CLI-only, WebUI, headless) `hermes eu-pii ui` is a stdlib `http.server` bound to `127.0.0.1` for the life of that process. It does not listen on other interfaces. `--port N` pins the port; omit it and the command prints the port it bound. The URL includes a token minted for that run. Requests without the token are rejected.

Tabs are Settings, Receipts, Vault, and Tools. Settings saves go through `hermes config set plugins.entries.eu-pii.settings.<key> <value>`. Vault values are masked until an explicit reveal. The purge button deletes persisted vault rows. Tools is the allowlist advisor: `allow` may be saved, `never` is refused, `review` needs confirmation. `observed` is the receipt `placeholders` count for that tool. The same actions exist as `hermes eu-pii config`, `vault`, and `tools`.

## Policy

`policy.example.yaml` is the default rule table (`policy_version: eu-pii-default-0.1.0`). Each class maps to an action (`allow`, `mask_and_forward`, `route_local`, `block`), a placeholder prefix, and a stable `rule_id`. Secrets and card security codes block. GDPR Art. 9 classes route local. Ordinary identifiers mask. City, amount, role, and similar low-risk classes allow, so the cloud model still has the non-identifying context.

Set `policy_path` to a YAML file with the same shape to replace the bundled policy. Unmapped classes use `defaults.unmapped_class_action` (`mask_and_forward`).

## Threat model

| What `eu-pii` v0.1 **STOPS** | What `eu-pii` v0.1 **DOES NOT STOP** (Explicit Non-Goals) |
|---|---|
| Plaintext EU PII (24 EU languages incl. Bulgarian Cyrillic) & secrets in user prompts and conversation history leaving via `llm_request` / `llm_execution`. | **Encoded / obfuscated payloads:** Base64, hex, rot13, gzipped blobs, homoglyph-substituted strings, or char-split tokens (`"8 0 0 1 0 1..."`). |
| Plaintext PII/secrets in tool arguments (`web_search`, `browser_exec`, `curl` string args, MCP calls, Slack/email send tools) via `pre_tool_call`. | **Direct shell/code file reads & sockets:** `terminal` running `curl -d @.env ...` or `execute_code` opening raw sockets where the secret never appears in the tool-call argument string. |
| Raw PII appearing inside `read_file` / `web_extract` / `terminal` **results** from reaching a cloud LLM on the next turn-loop step (`llm_request` scans all `role: "tool"` messages before wire send). | **Non-text / multimodal binary payloads:** Images (screenshots, scanned IDs/prescriptions), PDFs passed by binary URL, and audio/STT streams. |
| GDPR Art. 9 health/biometric/political/religious text leaking to hosted APIs when mapped to `route_local` or `block`. | **Indirect / quasi-identifier re-identification:** ("the sole pediatric neurosurgeon in Gabrovo hired in May 2024") when no surface NER entity triggers `route_local`. |
| Silent fail-open on missing ONNX weights, corrupt checksums, inference timeout, or unreachable local LLM backend. | **Prompt injection** that does not carry PII/secrets, **Hermes `safe_worker` runs** (where Hermes disables all plugins), **auxiliary calls** if operator leaves `auxiliary.*` on cloud without proxy, and **local host/root compromise** (Hermes `state.db` still stores local transcripts on the user's disk; opt-in `vault.db` is this plugin's at-rest PII store). |

## Receipts

Each evaluated call appends one JSON object to `<HERMES_HOME>/plugin-data/eu-pii/receipts.jsonl` (directory mode `0700`, file mode `0600`). The only keys are:

`ts`, `receipt_id`, `rule_id`, `verdict`, `entity_classes`, `payload_sha256`, `model_rev`, `policy_version`, `profile`, `tool_name`, `latency_ms`, `placeholders`, `prev_hash`, `record_hash`.

`entity_classes` is a map of class name to integer count. The record has no raw text, no offsets, and no placeholder table. `placeholders` is an integer, default 0: how many `[CLASS_N]` tokens that tool call carried. Chat receipts stay at 0. The tool advisor shows the figure as `observed`.

`payload_sha256` is HMAC-SHA256 of the canonical outbound payload, keyed with `receipt_hmac.key` (32 random bytes, mode `0600`, created once on first write, never logged). The salt is what stops a receipt from being a rainbow table for a short national id. To rotate the key, stop the process, remove `receipt_hmac.key`, and let the next write create a new one. Receipts written under the old key will not match a replay that uses the new key.

`prev_hash` / `record_hash` chain the log: `record_hash` is the SHA-256 of `prev_hash` + a newline + the canonical JSON of every other field, and `prev_hash` is the previous record's `record_hash` (empty on the very first record). The chain continues across restarts and across rotated archives, so deleting, reordering or editing a line is detectable offline with `verify_audit.py` from an `export` bundle. It is unkeyed on purpose — anyone can verify it; an attacker who can write the file could recompute it, which is why the keyed `payload_sha256` stays as-is.

When `receipts.jsonl` grows past `receipts_max_mb` (default 25), it is renamed to `receipts.jsonl.1` and older archives shift to `.2`, `.3`, …, keeping `receipts_keep` (default 12) of them. The first record of a new file links to the last record of the previous one.

### External crosswalk

The plugin ships no regulatory prose. An auditor keeps their own `crosswalk.yaml` outside this repository and left-joins `receipts.jsonl` on `rule_id`:

```yaml
# External file. Not part of the eu-pii package.
mappings:
  eu_pii.art9_health.detected:
    gdpr: ["Art. 9(1)", "Art. 5(1)(c)", "Art. 32"]
    eu_ai_act: ["Art. 10(5)"]
    internal_controls: ["CTRL-PRIV-04", "CTRL-AIMS-DATA-02"]
```

Adding a framework, or editing control wording, changes that file only. Plugin code, policy rules, and old receipts stay as they are. `duckdb`, `jq`, or any SIEM can do the join (`count` by verdict, `p95` of `latency_ms`).

## Performance

Reproduce the release numbers with:

```bash
env -u PYTHONPATH python tests/bench_latency.py
```

The script calls `warm()`, which runs one synthetic 512-token forward pass inside the load lock, then scans every payload once without timing. The table is the next pass, so each token length has already been compiled. On this model that first 512-token `session.run` is the slow one (about 0.25–1.0 s on an Apple M4 Pro, and it can exceed `ner_timeout_ms` when the machine is busy). Later runs of the same shape are the steady state, which is why `warm()` pays the cost before `detect()` starts its timeout.

Spot checks on an otherwise idle session after `warm()`, same model, full Tier 1 + Tier 2: a 256-token text was about 30 ms, and a 1024-token text (3 stride windows) was about 199 ms. One 512-token window in that state was about 65–170 ms.

The 200-payload script on this Apple M4 Pro (`arm64`), seed `20261220`, verified `bardsai-v1`, 180 texts at 30–255 tokens and 20 texts at 961–1087 tokens:

| case | n | p50 ms | p95 ms | p99 ms | gate | status |
|---|---:|---:|---:|---:|---|---|
| tier1_all | 200 | 0.073 | 0.713 | 0.951 | p95 ≤ 1.0 | PASS |
| full_le_256 | 180 | 18.151 | 51.505 | 102.401 | p95 ≤ 75 | PASS |
| full_3windows | 20 | 242.305 | 279.977 | 293.048 | p95 ≤ 320 | PASS |

The gates are the DESIGN §7.2 values, **re-baselined in v0.1.0 on the measured CPU floor**: 75 ms for a warm full scan of ≤256 tokens on Apple Silicon (x86_64 gate 150 ms, not measured here) and 320 ms for the 3-window scan (measured p50 ≈ 242 ms, p95 ≈ 266–280 ms). The draft gates (45 ms / 140 ms) were below what this model can do on CPU: one warm `[1,512]` `session.run` is ~87 ms p50 and `[3,512]` ~250 ms p50 on an M4 Pro, and a padded 3-window batch is no faster (0.97×) than three single-window runs — so `batch_size` defaults to 1. The table above is one run; repeats put the ≤256-token p95 between about 51 and 84 ms and the 3-window p95 between about 266 and 366 ms on a busy machine — the numbers stay visible rather than trimmed.

## Disclosure

**What it writes.** Under `<HERMES_HOME>/plugin-data/eu-pii/` (default `~/.hermes/plugin-data/eu-pii/`):

- `receipts.jsonl` — privacy-safe JSONL audit records
- `receipts.jsonl.N` — rotated archives, up to `receipts_keep` (default 12)
- `receipt_hmac.key` — the per-install 32-byte HMAC key
- `models/<revision>/` — the four verified model files for the pinned revision (`config.json`, `tokenizer_config.json`, `tokenizer.json`, `model_quantized.onnx`)
- `manifest.verified.json` — the preset, revision, and the digests that were checked
- `vault.db` — only when `persist_vault` is true. SQLite file of the session placeholder map. Values are Fernet ciphertext. This is the at-rest PII store. Receipts stay zero-PII.
- `vault.key` — the Fernet key for `vault.db`, mode `0600`, created when persistence is on

With `persist_vault` left false (the default), the placeholder map stays in process memory and these two files are not written.

**What it listens on.** `hermes eu-pii ui` binds `127.0.0.1` for that process, with a per-run token in the URL. It is not a third outbound path. Anyone who can open the printed URL on that machine can reveal vault values while the process is running.

**What it sends.** Two network paths, and only those:

1. `hermes eu-pii fetch-model` downloads the four pinned files with the standard library from `https://huggingface.co/<repo>/resolve/<40-character revision>/<path>`. There is no telemetry and no account token in that request.
2. A `route_local` verdict POSTs the original, unmasked conversation to the operator's `local_base_url` (an OpenAI-compatible `/v1` server on loopback or a private network). If that URL is empty, not local, or the request fails, the gate blocks and does not call the configured cloud provider.

NER inference stays in-process. Receipts stay on disk. The plugin does not call a cloud PII API.

**Not legal or compliance advice.** `eu-pii` does not determine whether a deployment meets GDPR, the EU AI Act, or any other law. The `rule_id` strings are stable join keys for an auditor's own crosswalk.

## Development

```bash
env -u PYTHONPATH python -m pytest -q
env -u PYTHONPATH python -m ruff check .
env -u PYTHONPATH python tests/bench_latency.py
bash scripts/gates.sh
```

Unset `PYTHONPATH` when a Hermes process has exported another interpreter's site-packages. Run with this checkout's `.venv/bin/python` (or set `EU_PII_PYTHON` if `scripts/gates.sh` should use a different interpreter). Set `SKIP_HERMES=1` to skip the `hermes plugins` steps when the CLI is absent; the script also skips them when `hermes` is not on `PATH`.

`EU_PII_MODEL_DIR` overrides the model directory (default `<HERMES_HOME>/plugin-data/eu-pii/models/ce15d8ff8bf2` for `bardsai-v1`).

## License — why Apache-2.0

This plugin is Apache-2.0 (`LICENSE`).

Apache-2.0 is a permissive licence with no copyleft, so a company can ship the plugin inside a product. It includes an express patent grant. The MIT licence has no patent grant.

The upstream model repo [`bardsai/eu-pii-anonimization-multilang`](https://huggingface.co/bardsai/eu-pii-anonimization-multilang) is Apache-2.0 (Hugging Face Hub metadata `license:apache-2.0`). The Hermes Agent runtime is MIT: its `LICENSE` file is "MIT License, Copyright (c) 2025 Nous Research". Both licences are permissive. A plugin is separate code from the runtime, and MIT and Apache-2.0 can be used together. The plugin catalog expects a standard OSI licence and a `LICENSE` file in the repository.

Spec: [`docs/DESIGN-v0.1.md`](docs/DESIGN-v0.1.md). Examples: [`docs/EXAMPLES.md`](docs/EXAMPLES.md). Measured model facts: [`docs/STEP1-VERIFICATION.md`](docs/STEP1-VERIFICATION.md). Catalog template: [`docs/plugin-catalog-entry.yaml`](docs/plugin-catalog-entry.yaml).
