# `eu-pii` — Hermes Agent Privacy & Secret Egress Gate (`DESIGN-v0.1.md`)

**Status:** Implementation-ready v0.1 specification  
**License:** Apache-2.0 (matches `NousResearch/hermes-agent` and `bardsai/eu-pii-anonimization-multilang`)  
**Target Hermes Runtime:** `>=0.22.0`  
**Purpose:** Local, zero-egress privacy gate for Hermes Agent that detects EU PII (including GDPR Art. 9 special categories and Bulgarian/Cyrillic identifiers) and secrets **before outbound tool or LLM payloads leave the machine**, enforces a deterministic fail-closed policy (`allow | mask_and_forward | route_local | block`), and writes privacy-safe JSONL audit receipts.

> **Positioning boundary:** `eu-pii` is an engineering risk-triage and egress-control gate, **not** legal counsel or an automated GDPR/EU AI Act compliance certification.

---

## 0. Verified Ground Truth vs. Step-1 Checks

Verified directly against `NousResearch/hermes-agent` (`v0.22+`) source and Hugging Face Hub API before writing this spec:

### Verified Facts (No Guessing)
1. **Hermes LLM interception exists natively via middleware — NOT `pre_llm_call` alone:**
   - `pre_llm_call` (`agent/turn_context.py`) fires **once per user turn** and can only append context or veto (`{"action": "block", "message": "..."}`). It **cannot** rewrite/mask prompts and **never sees** step `2..N` tool-loop LLM requests carrying tool outputs.
   - `pre_api_request` (`agent/turn_api_request.py`) is **observer-only** (shallow copies, return values ignored).
   - **`llm_request` middleware** (`ctx.register_middleware("llm_request", fn)`) fires on **every** main-loop provider request (`turn 1` + all tool-loop iterations + `ctx.side_question`) and replaces wire `api_kwargs` via `{"request": new_kwargs, "source": "eu-pii", "reason": ...}` without mutating persisted transcript rows.
   - **`llm_execution` middleware** (`ctx.register_middleware("llm_execution", fn)`) wraps the physical provider call (`next_call(request)`), enabling **zero-egress short-circuiting** for `block` and **in-flight rerouting** to a local OpenAI-compatible server for `route_local` without touching `config.yaml` or Hermes core.
2. **Critical Hermes fail-open trap in middleware (`hermes_cli/middleware.py:206`, `turn_api_request.py:174`):**
   - If `llm_request` raises an exception, Hermes logs a warning and **sends `api_kwargs` unmodified**.
   - If `llm_execution` raises an exception *before* `next_call()`, Hermes logs a warning and **invokes the downstream cloud provider anyway**.
   - **Design consequence:** Both middleware callbacks MUST trap `BaseException` internally and never raise to enforce policy. On `block` or internal failure, `llm_execution` skips `next_call()` and returns a transport-valid synthetic refusal object (`ChatCompletions` / `Anthropic` / `CodexResponses` / `Bedrock`).
3. **Hermes tool interception (`pre_tool_call`):**
   - `pre_tool_call` (`hermes_cli/plugins.py:1290`, `plugins_dispatch.py:60`) natively supports `None` (`allow`), `{"action": "modify", "args": masked_args}` (`mask_and_forward`), and `{"action": "block", "message": "..."}` (`block`), and is **natively fail-closed** on callback timeout or exception.
4. **Catalog neighborhood delta (verified against `plugin-catalog/*.yaml`):**
   - `hermes-pii` (English spaCy/Presidio, **fail-open** on missing model, user messages only, ignores tool args/outputs), `desensitize` (Chinese LLM/regex, fail-open), `privacy-xray` (stdlib canary observer, `guard: false`), `secretshield` (secrets regex only), `incognito` (ephemeral session burner), `confidential-mode` (TEE/host lock).
   - **Clear gap filled by `eu-pii`:** Zero-cloud INT8 ONNX EU-24 NER (incl. GDPR Art. 9 + Cyrillic/BG) + checksum floor (BG EGN, IBAN, Luhn, JWT/keys) + **fail-closed** 4-way policy across **both** tool calls and LLM loops + `rule_id` JSONL receipts.
5. **Verified `bardsai/eu-pii-anonimization-multilang` model artifacts:**
   - Repo SHA: `ce15d8ff8bf2161ab0c04f3346ff951f5dae72d4` (`apache-2.0`, `XLMRobertaForTokenClassification`, `max_length: 512`, `vocab_size: 250002`).
   - Only 4 files (~295.5 MB total) are needed; skip the 1.11 GB `model.safetensors` and 1.11 GB FP32 `onnx/model.onnx`:
     - `onnx/model_quantized.onnx` — `278,736,360` bytes, LFS SHA-256: `8c9f555c743ed14eb7e505ff9d9c7785775a1671fd14031af33f424de8bd0e7b`
     - `tokenizer.json` — `16,781,584` bytes, LFS SHA-256: `2464f9721707cb3d5edcf9a3d73454b13e8a7b3bb8fdba94b3de3d843f30e946`
     - `config.json` (`4,979` bytes) + `tokenizer_config.json` (`314` bytes)
   - `config.json` `id2label` contains **69 labels (`0..68`) = `O` + 35 distinct entity types** (`CONTACT_HANDLE` and `PERSON_ALIAS` have `B-` tags only, no `I-` tag — decoder must pool `B-` and `I-` per base class without assuming symmetric `I-` IDs).
   - **Zero PyTorch/Transformers dependency needed:** `onnxruntime` + `tokenizers` + `numpy` run the model directly (~25 MB of wheels instead of >2 GB).

### Assumptions Flagged for Step-1 Verification
- **A1 (ONNX input tensor names):** Optimum exports of XLM-RoBERTa (`type_vocab_size=1`) normally expect `input_ids` and `attention_mask` (`int64[batch, seq]`), with output `logits` (`float32[batch, seq, 69]`), though some exports include `token_type_ids`. *Step-1 check:* inspect `[i.name for i in sess.get_inputs()]` and feed zeroed `token_type_ids` iff present.
- **A2 (`config.json` / `tokenizer_config.json` raw SHA-256):** HF tree API exposes git-blob SHA-1 for non-LFS files (`1b11c2df...`, `afdb8b36...`). *Step-1 check:* compute and hardcode exact SHA-256 digests of those two small JSON files at commit `ce15d8ff8bf2161ab0c04f3346ff951f5dae72d4`.
- **A3 (Upstream `bardsai` v3 note):** `bardsai`'s README now flags `bardsai/eu-pii-anonimization-multilang-v3` (`091984b5fbce4c161abc4776ed0f4e3206e1b374`, ModernBERT, PIIMB F2 `0.927` vs `0.685`, 37 classes, same `onnx/model_quantized.onnx` + `tokenizer.json` contract). v0.1 pins `bardsai/eu-pii-anonimization-multilang` per spec and keeps a 2-entry `PINNED_MODELS` table (`bardsai-v1` default, `bardsai-v3` optional pin) behind the exact same `OnnxNerDetector` class.

---

## 1. Exact Hermes Integration Points

### 1.1 Manifest (`plugin.yaml`)
Note: `manifest_version` is intentionally omitted (v1 default) while declaring `provides_hooks` and `provides_middleware`, matching `hermes plugins validate` (`hermes_cli/plugin_validate.py:537`) with zero warnings.

```yaml
name: eu-pii
version: "0.1.0"
description: "Local zero-egress EU PII and secret privacy gate (INT8 ONNX + deterministic checksums, fail-closed policy, privacy-safe JSONL receipts)."
author: "eu-pii contributors"
license: "Apache-2.0"
kind: standalone
requires_hermes: ">=0.22.0"
provides_tools: []
provides_hooks:
  - pre_tool_call
  - pre_auxiliary_call
  - transform_llm_output
  - on_session_end
  - on_session_reset
  - on_session_delete
provides_middleware:
  - llm_request
  - llm_execution
requires_env: []
python_dependencies:
  - "onnxruntime>=1.18.0,<2.0.0"
  - "tokenizers>=0.19.0,<1.0.0"
  - "numpy>=1.26.0,<3.0.0"
  - "pyyaml>=6.0,<7.0"
config_schema:
  enabled_gate:
    type: boolean
    default: true
    description: "Master switch when plugin is enabled in profile."
  policy_path:
    type: string
    default: ""
    description: "Optional path to custom policy YAML (defaults to bundled policy.example.yaml)."
  fail_mode:
    type: string
    default: "block"
    description: "Safe fallback on model missing/timeout/error: 'block' or 'route_local'."
  model_preset:
    type: string
    default: "bardsai-v1"
    description: "Pinned HF ONNX model preset ('bardsai-v1' or 'bardsai-v3')."
  ner_timeout_ms:
    type: integer
    default: 1500
    description: "Hard wall-clock budget per ONNX scan before failing closed."
  local_base_url:
    type: string
    default: ""
    description: "Local OpenAI-compatible /v1 endpoint for route_local (loopback or explicit RFC1918 host)."
  local_model:
    type: string
    default: ""
    description: "Model ID sent to local_base_url when verdict is route_local."
  local_timeout_s:
    type: integer
    default: 60
    description: "HTTP timeout in seconds for route_local requests."
  rehydrate_responses:
    type: boolean
    default: true
    description: "Restore [CLASS_N] placeholders in final assistant replies (holds stream while active)."
  rehydrate_allowlist_tools:
    type: list
    default: []
    description: "Default-deny list of local-only tools allowed to receive re-hydrated [CLASS_N] arguments."
  receipts_max_mb:
    type: integer
    default: 25
    description: "Rotate receipts.jsonl -> receipts.jsonl.1 once file exceeds this size."
```

### 1.2 User Configuration (`~/.hermes/config.yaml`)
Hermes stores plugin settings under `plugins.entries.<id>.settings` (`ctx.get_config(key, default)`):

```yaml
plugins:
  enabled:
    - eu-pii
  entries:
    eu-pii:
      settings:
        fail_mode: block                        # block | route_local
        local_base_url: "http://127.0.0.1:8080/v1"
        local_model: "mlx-community/Qwen2.5-7B-Instruct-4bit"
        rehydrate_responses: true
        rehydrate_allowlist_tools: []           # NEVER add external/network tools here
```

### 1.3 Hook, Middleware & Storage Wiring (`__init__.py::register(ctx)`)
All persistent files live strictly inside `plugins.plugin_storage.plugin_data_dir("eu-pii")` (`<HERMES_HOME>/plugin-data/eu-pii/`, permissions `0700` dir / `0600` files) — **zero private Hermes core imports** (passes `hermes_cli/data/plugin_api.json` audit cleanly).

| Surface | Registration Call | Exact Role in `eu-pii` |
|---|---|---|
| **Tool egress gate** | `ctx.register_hook("pre_tool_call", on_pre_tool_call)` | Scans recursive string leaves of `args`. Returns `None` (`allow`), `{"action": "modify", "args": masked}` (`mask_and_forward`), or `{"action": "block", "message": ...}` (`block` or `route_local` on non-local tools, since arbitrary tools have no OpenAI local endpoint). |
| **LLM payload rewriter** | `ctx.register_middleware("llm_request", on_llm_request)` | Scans outbound messages (`messages` for Chat Completions/Anthropic/Bedrock; `input` + `instructions` for Responses API). Stores `Decision` keyed by `api_request_id`. On `mask_and_forward`, returns `{"request": masked_kwargs, "source": "eu-pii", "reason": rule_id}`. On `block`/`route_local`, scrubs sensitive message content in `request` as defense-in-depth for `llm_execution`. |
| **LLM execution gate & router** | `ctx.register_middleware("llm_execution", on_llm_execution)` | Pops `Decision` for `api_request_id` (if missing → fail closed!). `allow`/`mask_and_forward` → calls `next_call(request)`. `block` → skips `next_call()`, returns synthetic refusal matching `api_mode`. `route_local` → skips `next_call()`, POSTs original unmasked conversation to `local_base_url` (loopback/LAN verified); on missing config or HTTP failure → fails closed to synthetic `block`. |
| **Reply re-hydrator** | `ctx.register_hook("transform_llm_output", on_transform_output, hold_stream=True)` | Hold streaming when `rehydrate_responses: true` so `[PERSON_1]` never flashes on screen; replaces placeholders from in-memory `SessionVault` before SQLite persistence and UI delivery. |
| **Auxiliary call observer** | `ctx.register_hook("pre_auxiliary_call", on_pre_auxiliary)` | Hermes auxiliary calls (`titling`, `compression`, `vision`) bypass `llm_execution`. Scans payload and writes a receipt (`verdict: "observed_aux_bypass"` if PII hits a non-local auxiliary host) so leakage is never silent. |
| **Vault purge** | `ctx.register_hook("on_session_end" / "on_session_reset" / "on_session_delete", ...)` | Evicts session placeholder maps (`on_session_reset`/`delete` immediately; `on_session_end` refreshes sliding TTL since Hermes fires `on_session_end` per turn on some gateway surfaces). |
| **CLI subcommands** | `ctx.register_cli_command("eu-pii", ...)` | Registers `hermes eu-pii {status,fetch-model,test,receipts}`. *(Note: under `plugins.isolation: host`, Hermes skips `register_cli_command`; `python -m eu_pii ...` exposes the identical CLI.)* |

### 1.4 CLI Subcommands (`hermes eu-pii ...`)
- `hermes eu-pii fetch-model [--preset bardsai-v1] [--force]` — Downloads only the 4 pinned files via stdlib `urllib.request` from `https://huggingface.co/<repo>/resolve/<40-char-sha>/<path>` into `plugin_data_dir("eu-pii") / "models" / <sha[:12]>`, verifies exact byte size + SHA-256 before atomic rename, runs a 1-sentence ONNX smoke inference, and writes `manifest.verified.json`.
- `hermes eu-pii status [--json]` — Prints model verification state, ONNX provider/latency probe, active policy version & digest, `fail_mode`, `local_base_url` reachability probe, and **warns if Hermes `auxiliary.*` or `compression` routes point to cloud providers**.
- `hermes eu-pii test [--text "..." | --fixture all]` — Runs Tier 1 + Tier 2 + policy locally and prints detected entity classes, character offsets (lengths only unless `--show-masked` prints the masked text), verdict, `rule_id`, and latency — **never writes test inputs to production `receipts.jsonl`**.
- `hermes eu-pii receipts [--tail 20] [--verdict block] [--verify]` — Reads and filters `receipts.jsonl` and checks strict zero-raw-PII schema invariants.

### 1.5 Optional Zero-Core-Patch Loopback Proxy for Auxiliary Calls
Because Hermes core's `pre_auxiliary_call` is observer-only today, operators wanting hard blocking/masking on background title/compression calls without patching Hermes core have two built-in options documented in `status`:
1. **Zero-daemon config pin (recommended):** point `auxiliary` tasks in `config.yaml` at the same `local_base_url` (`http://127.0.0.1:8080/v1`). `eu-pii` verifies local loopback destination in `pre_auxiliary_call` and records `allow`.
2. **Optional `hermes eu-pii proxy` subcommand (v0.1.1 / stretch):** a 90-line stdlib `http.server` on `127.0.0.1:18991/v1` wrapping the exact same `PrivacyGate` before forwarding upstream, usable as `auxiliary.<task>.base_url`.

---

## 2. Module & File Layout

Flat directory plugin (6 Python modules, ~950 LOC total, zero deep package ceremony):

```text
hermes-eu-pii/
├── plugin.yaml            # Hermes manifest, capabilities & config_schema
├── pyproject.toml         # PEP 621 deps, ruff/pytest config, `python -m eu_pii` entry
├── policy.example.yaml    # Default deterministic policy & rule_id table
├── LICENSE                # Apache-2.0
├── README.md              # 60-sec quickstart, threat model & catalog disclosure
├── __init__.py            # register(ctx), Hermes hook/middleware adapters, synthetic responses (~180 LOC)
├── tier1.py               # Regex + checksum validators: Secrets/JWT, IBAN, Luhn, BG EGN, Email, Phone, IP (~190 LOC)
├── onnx_ner.py            # Pinned HF downloader/verifier + tokenizers sliding-window INT8 ONNX runner (~210 LOC)
├── gate.py                # Policy loader, span merge, fixpoint masker, in-memory SessionVault, local router (~200 LOC)
├── receipts.py            # 0600 JSONL append writer, size rotation, schema guard (~80 LOC)
├── cli.py                 # `hermes eu-pii {status,fetch-model,test,receipts}` handlers (~110 LOC)
└── tests/
    ├── test_tier1_validators.py
    ├── test_pipeline_and_fixpoint.py
    ├── test_fail_closed_and_hooks.py
    ├── test_zero_leak_receipts.py
    └── bench_latency.py
```

**Dependency direction (strictly acyclic):**  
`__init__.py` / `cli.py` → `gate.py` → (`tier1.py`, `onnx_ner.py`, `receipts.py`).  
Single state owners: `SessionVault` inside `gate.py` owns placeholder maps; `ReceiptWriter` in `receipts.py` owns disk I/O; `OnnxNerDetector` in `onnx_ner.py` owns the lazily loaded singleton `onnxruntime.InferenceSession` guarded by a `threading.Lock` on init (ONNX `session.run()` itself is thread-safe and lock-free).

---

## 3. Detection & Fixpoint Masking Pipeline

```text
Outbound Text (UTF-8 str, codepoint indices 0..N, NO length-changing NFKC!)
   │
   ├─► 0. Protected Span Scan: _PLACEHOLDER_RE = r"\[[A-Z][A-Z0-9_]{1,31}_[1-9]\d{0,5}\]"
   │
   ├─► 1. Tier 1 (0.1–0.5 ms, pure Python regex + checksums):
   │      SECRET_KEY / JWT (header JSON check) · BG_EGN (date + mod-11) · IBAN (mod-97)
   │      PAYMENT_CARD (Luhn) · EMAIL_ADDRESS · PHONE_NUMBER · IP_ADDRESS (ipaddress stdlib)
   │
   ├─► 2. Tier 2 (8–35 ms, INT8 ONNX `bardsai/eu-pii-anonimization-multilang`):
   │      `tokenizers` 512-tok windows (stride 128) ─► `onnxruntime` CPUExecutionProvider
   │      ─► trim SentencePiece leading whitespace (`▁`) ─► word-level B-/I- prob pooling
   │      ─► per-class confidence threshold (0.50 Art. 9 / 0.65 standard)
   │
   ├─► 3. Filter & Merge:
   │      Drop any candidate overlapping a Step-0 Protected Placeholder Span
   │      Resolve overlaps by (-policy_severity, -coverage, tier_1_first, -confidence)
   │
   └─► 4. Verdict Lattice: max(verdicts) over {allow < mask_and_forward < route_local < block}
          ├─ block           ─► refuse + write receipt
          ├─ route_local     ─► divert full call to local_base_url (or block if unset/down) + receipt
          ├─ mask_and_forward ─► splice [CLASS_k] right-to-left, update SessionVault + receipt
          └─ allow           ─► forward untouched (receipt optional via log_allows: false)
```

### 3.1 Tier 1 Checksum Specifications (`tier1.py`)
- **Bulgarian EGN (`BG_EGN`):** Match `(?<!\d)\d{10}(?!\d)`. Parse `yy = int(s[:2])`, `mm = int(s[2:4])`, `dd = int(s[4:6])`. Map `01..12 -> 1900+yy, mm`; `21..32 -> 1800+yy, mm-20`; `41..52 -> 2000+yy, mm-40`; else reject. Verify `datetime.date(year, month, dd)` exists. Compute `w = (2, 4, 8, 5, 10, 9, 7, 3, 6)`; `chk = sum(int(s[i]) * w[i] for i in range(9)) % 11`; `chk = 0 if chk == 10 else chk`; valid iff `int(s[9]) == chk`. *(Rejects Unix timestamps and 99.7%+ of random 10-digit numbers in <5 µs.)*
- **IBAN (`BANK_ACCOUNT_IDENTIFIER`):** Match `\b[A-Z]{2}\d{2}(?:[ -]?[A-Z0-9]{4}){2,7}(?:[ -]?[A-Z0-9]{1,3})?\b`, strip spaces/hyphens, check per-country ISO-13616 length (`BG:22`, `DE:22`, `FR:27`, `PL:28`, etc.), move first 4 chars to tail, `A..Z -> 10..35`, require `int(digits) % 97 == 1`.
- **Payment Card (`PAYMENT_CARD`):** 13–19 digits with uniform `' '` or `'-'` separators, reject constant-digit strings, require Luhn mod-10 == 0.
- **Secrets (`AUTH_SECRET`):** Vendor prefixes (`sk-`, `sk-ant-`, `gh[pousr]_`, `github_pat_`, `AKIA`, `AIza`, `xox[baprs]-`, `sk_live_`, PEM private key headers, `Authorization: Bearer ...`) + 3-segment JWT where base64url-decoded segment 1 parses as JSON containing `"alg"`.

### 3.2 Cyrillic, Unicode & Subword Offset Integrity (`onnx_ner.py`)
1. **Zero length-changing normalization:** Never call `NFKC`/`NFKD` before offset slicing (`"№"` → `"No"` shifts every subsequent Cyrillic character offset by `+1` and corrupts spans). Scan the exact Python `str` that will be spliced.
2. **Rust `tokenizers` character offsets + SentencePiece `▁` fix:** `tokenizers.Tokenizer.from_file("tokenizer.json")` returns Unicode codepoint offsets `(char_start, char_end)` (not UTF-8 byte offsets), so 2-byte Cyrillic codepoints (`А–я`) index `text[start:end]` directly. However, XLM-RoBERTa's Metaspace pre-tokenizer attaches the preceding space (`▁`, U+2581) to the token's offset span (`" за Мария"` gives offset `(3, 9)` = `" Мария"`). Increment `start` while `start < end - 1 and text[start].isspace()` so `"за [PERSON_NAME_1]"` preserves its separating space.
3. **Sliding-window pooling (>512 tokens):** Enable truncation at `max_length=512, stride=128` with `return_overflowing_tokens=True`. Run windows in mini-batches (`batch_size`, default 1 — measured: padded batching is not faster on CPU than one `session.run` per window). Pool `B-X` and `I-X` softmax probabilities onto character positions, average across overlapping stride regions, group contiguous word tokens (`[^\s,;|"<>()\[\]{}*^]+` with edge punctuation `«»„“"().,;:!?` trimmed), and merge adjacent same-class words when `P(B-) < 0.5` and no paragraph break `\n\n` intervenes (proven word-decoding recipe from `bardsai`).

### 3.3 Span Overlap Resolution & Fixpoint Guarantee
1. **Placeholder immunity (Fixpoint):** Any span overlapping `_PLACEHOLDER_RE` (`\[[A-Z][A-Z0-9_]{1,31}_[1-9]\d{0,5}\]`) is discarded before policy evaluation. Therefore, re-scanning conversation history on turn `2..N` never re-masks `[PERSON_NAME_1]` into `[[ACCOUNT_IDENTIFIER_1]]`, and `mask(mask(x, s), s) == mask(x, s)` holds strictly.
2. **Overlap resolution:** Candidate spans carry `(start, end, entity_class, action, severity, tier, confidence)` where `severity` is `allow=0, mask_and_forward=1, route_local=2, block=3`.
   - **Rule A (Severity dominance):** A lower-severity span NEVER masks over or suppresses an overlapping higher-severity span (e.g., an `AUTH_SECRET` [`block`] embedded inside a `POSTAL_ADDRESS` [`mask_and_forward`] still triggers `block`).
   - **Rule B (Envelope merge at equal severity):** When Tier 1 and Tier 2 overlap with `mask_and_forward` (e.g., Tier 1 matches `8001010008` as `BG_EGN` and Tier 2 matches `8001010008` as `PERSON_IDENTIFIER`), merge bounds to `[min(s1, s2), max(e1, e2))` so zero boundary characters leak, and assign Tier 1's canonical class whenever Tier 1 covers `>= 80%` of non-space chars (yielding `[BG_EGN_1]` instead of generic `[PERSON_IDENTIFIER_1]`).
3. **Right-to-left splicing & stable numbering:** Accepted `mask_and_forward` spans are sorted by `start` descending before replacement. `SessionVault.get_or_mint(session_id, placeholder_prefix, raw_text)` returns the **same** `[PERSON_NAME_1]` whenever `"Мария Иванова"` reappears later in the same session, keeping entity coreference coherent for the cloud model and preserving prompt-cache prefixes.

---

## 4. Policy Config Example (`policy.example.yaml`)

```yaml
policy_version: "eu-pii-default-0.1.0"

defaults:
  unmapped_class_action: mask_and_forward
  unmapped_rule_id: "eu_pii.unmapped_entity.detected"
  fail_mode: block                         # block | route_local
  log_allows: false                        # true writes receipts on clean `allow` calls too
  thresholds:
    default: 0.65
    art9: 0.50                             # higher recall on GDPR Art. 9 special categories

# Actions: allow | mask_and_forward | route_local | block
rules:
  # ── Secrets & Credentials (Hard Block — never leave machine, never mask-and-hope) ──
  AUTH_SECRET:
    action: block
    placeholder: SECRET
    rule_id: "eu_pii.secret_key.detected"
  PAYMENT_CARD_SECURITY:
    action: block
    placeholder: CVV
    rule_id: "eu_pii.payment_cvv.detected"

  # ── GDPR Art. 9 Special Categories + Criminal Offences (Route Local, else Block) ──
  HEALTH_DATA:
    action: route_local
    threshold_group: art9
    placeholder: HEALTH
    rule_id: "eu_pii.art9_health.detected"
  BIOMETRIC_DATA:
    action: route_local
    threshold_group: art9
    placeholder: BIOMETRIC
    rule_id: "eu_pii.art9_biometric.detected"
  ETHNIC_ORIGIN:
    action: route_local
    threshold_group: art9
    placeholder: ETHNIC_ORIGIN
    rule_id: "eu_pii.art9_ethnic_origin.detected"
  POLITICAL_OPINION:
    action: route_local
    threshold_group: art9
    placeholder: POLITICAL
    rule_id: "eu_pii.art9_political.detected"
  RELIGION_OR_BELIEF:
    action: route_local
    threshold_group: art9
    placeholder: RELIGION
    rule_id: "eu_pii.art9_religion.detected"
  SEXUAL_ORIENTATION:
    action: route_local
    threshold_group: art9
    placeholder: ORIENTATION
    rule_id: "eu_pii.art9_sexual_orientation.detected"
  TRADE_UNION_MEMBERSHIP:
    action: route_local
    threshold_group: art9
    placeholder: UNION
    rule_id: "eu_pii.art9_trade_union.detected"
  CRIMINAL_OFFENCE_DATA:
    action: route_local
    threshold_group: art9
    placeholder: CRIMINAL_RECORD
    rule_id: "eu_pii.art10_criminal.detected"

  # ── High-Risk National & Financial Identifiers (Mask & Forward by default) ──
  BG_EGN:
    action: mask_and_forward
    placeholder: EGN
    rule_id: "eu_pii.bg_egn.detected"
  PERSON_IDENTIFIER:
    action: mask_and_forward
    placeholder: NATIONAL_ID
    rule_id: "eu_pii.national_id.detected"
  DOCUMENT_IDENTIFIER:
    action: mask_and_forward
    placeholder: DOC_ID
    rule_id: "eu_pii.document_id.detected"
  BANK_ACCOUNT_IDENTIFIER:
    action: mask_and_forward
    placeholder: IBAN
    rule_id: "eu_pii.iban.detected"
  PAYMENT_CARD:
    action: mask_and_forward
    placeholder: CARD
    rule_id: "eu_pii.payment_card.detected"
  ACCOUNT_IDENTIFIER:
    action: mask_and_forward
    placeholder: ACCOUNT
    rule_id: "eu_pii.account_id.detected"

  # ── Direct & Indirect Personal / Org Identifiers (Mask & Forward) ──
  PERSON_NAME:
    action: mask_and_forward
    placeholder: PERSON
    rule_id: "eu_pii.person_name.detected"
  PROPER_NAME:
    action: mask_and_forward
    placeholder: NAME
    rule_id: "eu_pii.proper_name.detected"
  PERSON_ALIAS:
    action: mask_and_forward
    placeholder: ALIAS
    rule_id: "eu_pii.person_alias.detected"
  EMAIL_ADDRESS:
    action: mask_and_forward
    placeholder: EMAIL
    rule_id: "eu_pii.email.detected"
  PHONE_NUMBER:
    action: mask_and_forward
    placeholder: PHONE
    rule_id: "eu_pii.phone.detected"
  POSTAL_ADDRESS:
    action: mask_and_forward
    placeholder: ADDRESS
    rule_id: "eu_pii.postal_address.detected"
  GEO_LOCATION:
    action: mask_and_forward
    placeholder: GEO
    rule_id: "eu_pii.geo_location.detected"
  DATE_OF_BIRTH:
    action: mask_and_forward
    placeholder: DOB
    rule_id: "eu_pii.dob.detected"
  IP_ADDRESS:
    action: mask_and_forward
    placeholder: IP
    rule_id: "eu_pii.ip_address.detected"
  DEVICE_IDENTIFIER:
    action: mask_and_forward
    placeholder: DEVICE_ID
    rule_id: "eu_pii.device_id.detected"
  VEHICLE_IDENTIFIER:
    action: mask_and_forward
    placeholder: VEHICLE_ID
    rule_id: "eu_pii.vehicle_id.detected"
  CONTACT_HANDLE:
    action: mask_and_forward
    placeholder: HANDLE
    rule_id: "eu_pii.contact_handle.detected"
  IDENTIFYING_LINK:
    action: mask_and_forward
    placeholder: PRIVATE_URL
    rule_id: "eu_pii.identifying_link.detected"
  ORGANIZATION_NAME:
    action: mask_and_forward
    placeholder: ORG
    rule_id: "eu_pii.org_name.detected"
  ORGANIZATION_IDENTIFIER:
    action: mask_and_forward
    placeholder: ORG_ID
    rule_id: "eu_pii.org_id.detected"

  # ── Low-Risk Contextual Classes (Allow by default to preserve utility) ──
  LOCATION:
    action: allow
    placeholder: LOCATION
    rule_id: "eu_pii.city_country.detected"
  FINANCIAL_AMOUNT:
    action: allow
    placeholder: AMOUNT
    rule_id: "eu_pii.financial_amount.detected"
  PERSON_ROLE_OR_TITLE:
    action: allow
    placeholder: ROLE
    rule_id: "eu_pii.role_title.detected"
  PERSON_ATTRIBUTE:
    action: allow
    placeholder: ATTRIBUTE
    rule_id: "eu_pii.person_attribute.detected"
  DOCUMENT_REFERENCE:
    action: allow
    placeholder: DOC_REF
    rule_id: "eu_pii.document_ref.detected"

# Reserved system fail-closed rule_ids (always emitted automatically on error):
# - eu_pii.model_missing.fail_closed
# - eu_pii.model_checksum_mismatch.fail_closed
# - eu_pii.model_timeout.fail_closed
# - eu_pii.model_error.fail_closed
# - eu_pii.route_local_unavailable.fail_closed
```

---

## 5. Reversible Mapping & Threat Model

### 5.1 In-Memory `SessionVault` Lifecycle (`gate.py`)
- **Structure:** Thread-safe (`threading.RLock`) bounded LRU dictionary in process RAM only:  
  `_sessions: OrderedDict[session_id, SessionMap]` where `max_sessions = 128`, `max_entries_per_session = 2048`, `idle_ttl_s = 3600`.
- **Bijective per-session table:**
  - `forward: dict[tuple[str, str], str]` — `(placeholder_prefix, exact_raw_value) -> "[PERSON_1]"`
  - `reverse: dict[str, str]` — `"[PERSON_1]" -> exact_raw_value`
- **Zero-disk invariant:** `SessionVault` has no serializer, no `__repr__` value dump (`__repr__` prints `"<SessionVault sessions=N entries=M>"` only), never touches `ctx.state`, `sqlite3`, or logs.
- **Re-hydration boundaries (preventing cloud-tool exfiltration):**
  1. **Assistant final text (`transform_llm_output` with `hold_stream=True`):** Replaces `[CLASS_N]` tokens in `response_text` for `session_id` before the user sees or stores the reply.
  2. **Tool calls (`pre_tool_call`):** **Default-deny (`rehydrate_allowlist_tools: []`).** If a cloud LLM receives `[IBAN_1]` and calls `web_search(query="[IBAN_1]")`, `eu-pii` MUST NOT re-hydrate `[IBAN_1]` into an outbound tool call — otherwise a prompt-injected cloud model could use any external tool as an oracle to exfiltrate masked PII! Only operator-allowlisted local-only tools (if explicitly configured) receive re-hydrated values.
- **Teardown:** Immediately cleared on `on_session_reset`, `on_session_delete`, `ctx.on_unload`, and lazily purged on `idle_ttl_s` expiry.

### 5.2 Honest v0.1 Threat Model

| What `eu-pii` v0.1 **STOPS** | What `eu-pii` v0.1 **DOES NOT STOP** (Explicit Non-Goals) |
|---|---|
| Plaintext EU PII (24 EU languages incl. Bulgarian Cyrillic) & secrets in user prompts and conversation history leaving via `llm_request` / `llm_execution`. | **Encoded / obfuscated payloads:** Base64, hex, rot13, gzipped blobs, homoglyph-substituted strings, or char-split tokens (`"8 0 0 1 0 1..."`). |
| Plaintext PII/secrets in tool arguments (`web_search`, `browser_exec`, `curl` string args, MCP calls, Slack/email send tools) via `pre_tool_call`. | **Direct shell/code file reads & sockets:** `terminal` running `curl -d @.env ...` or `execute_code` opening raw sockets where the secret never appears in the tool-call argument string. |
| Raw PII appearing inside `read_file` / `web_extract` / `terminal` **results** from reaching a cloud LLM on the next turn-loop step (`llm_request` scans all `role: "tool"` messages before wire send). | **Non-text / multimodal binary payloads:** Images (screenshots, scanned IDs/prescriptions), PDFs passed by binary URL, and audio/STT streams. |
| GDPR Art. 9 health/biometric/political/religious text leaking to hosted APIs when mapped to `route_local` or `block`. | **Indirect / quasi-identifier re-identification:** ("the sole pediatric neurosurgeon in Gabrovo hired in May 2024") when no surface NER entity triggers `route_local`. |
| Silent fail-open on missing ONNX weights, corrupt checksums, inference timeout, or unreachable local LLM backend. | **Prompt injection** that does not carry PII/secrets, **Hermes `safe_worker` runs** (where Hermes disables all plugins), **auxiliary calls** if operator leaves `auxiliary.*` on cloud without proxy, and **local host/root compromise** (Hermes `state.db` still stores local transcripts on the user's disk). |

---

## 6. Receipt Schema + Future Crosswalk Hook

### 6.1 Append-Only JSONL Receipt (`<HERMES_HOME>/plugin-data/eu-pii/receipts.jsonl`)
File created with `os.open(..., O_CREAT | O_APPEND | O_WRONLY, 0o600)` inside a `0o700` directory; rotated atomically to `receipts.jsonl.1` at `receipts_max_mb`.

**Exact JSONL record example (1 line per evaluated call):**
```json
{"ts":"2026-12-20T11:42:08.419Z","receipt_id":"rcpt_019b3b8e7f2a7c9184d0e112a9f0","rule_id":"eu_pii.art9_health.detected","verdict":"route_local","entity_classes":{"BG_EGN":1,"HEALTH_DATA":2,"PERSON_NAME":1},"payload_sha256":"9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08","model_rev":"bardsai/eu-pii-anonimization-multilang@ce15d8ff8bf2","policy_version":"eu-pii-default-0.1.0@sha256:4a1e9c2b","profile":"default","tool_name":"llm:chat_completions","latency_ms":19.4}
```

- **Deterministic `rule_id` tie-breaker:** When multiple classes fire in one payload (above: `BG_EGN` [`mask_and_forward`], `PERSON_NAME` [`mask_and_forward`], `HEALTH_DATA` [`route_local`]), `verdict` takes the lattice maximum (`route_local`) and `rule_id` takes the winning severity's rule (`eu_pii.art9_health.detected`; ties broken by `tier=1` first, then lexical sort on `rule_id`). All triggered classes are still tallied as integer counts in `entity_classes`.
- **Zero-PII hard check in `receipts.py`:** Before writing, `ReceiptWriter` validates the exact allowlisted top-level keys (`ts`, `receipt_id`, `rule_id`, `verdict`, `entity_classes`, `payload_sha256`, `model_rev`, `policy_version`, `profile`, `tool_name`, `latency_ms`) and asserts `all(isinstance(v, int) for v in entity_classes.values())`. Note: `payload_sha256` is the SHA-256 of the canonical outbound payload **salted with a per-install random 32-byte key** (`receipt_hmac.key`, `0600`) via `hmac.new(key, payload_bytes, sha256)` so receipts prove payload identity for audit replay without allowing rainbow-table brute-forcing of standalone 10-digit EGNs!

### 6.2 How External BYO Crosswalks Work (Zero ISO Text Bundled)
`eu-pii` ships **zero** regulatory prose or copyrighted ISO text; its only compliance contract is the stable `rule_id` string in `receipts.jsonl`. An enterprise DPO or auditor maintains their own private `crosswalk.yaml` outside the plugin repository mapping each `rule_id` to their licensed control framework IDs (e.g., GDPR articles, EU AI Act articles, ISO/IEC 27001:2022 Annex A control IDs, or ISO/IEC 42001:2023 A.x IDs). Any offline reporter (`duckdb`, `jq`, Python script, SIEM) left-joins `receipts.jsonl` on `rule_id` against `crosswalk.yaml` at audit time to render control-grouped evidence tables (`count(verdict)`, `p95(latency_ms)`, `0 fail-open events`). Adding a new standard (e.g., NIS2, DORA, national health rules) or updating internal control wording edits only the external `crosswalk.yaml` — zero plugin code, policy rules, or historical receipts ever change.

```yaml
# External user-owned file (NOT shipped in eu-pii repo):
mappings:
  eu_pii.art9_health.detected:
    gdpr: ["Art. 9(1)", "Art. 5(1)(c)", "Art. 32"]
    eu_ai_act: ["Art. 10(5)"]
    internal_controls: ["CTRL-PRIV-04", "CTRL-AIMS-DATA-02"]   # user maps licensed ISO IDs here
```

---

## 7. Test Plan & Release Gates

### 7.1 Automated Test Suite (`pytest`)
1. **Tier 1 Checksum Precision (`test_tier1_validators.py`):**
   - **Bulgarian EGN:** valid 19xx (`8001010008`), valid 20xx (`054215123X` valid check digit), valid 18xx (`952512...`), invalid Feb 29 non-leap (`234229000X`), invalid mod-11 check digit, and 10-digit Unix timestamps (`1734688800`) + phone numbers (`0888123456` unless valid EGN date+mod11) asserting **0 false positives on timestamps**.
   - **IBAN & Cards:** valid BG IBAN (`BG80BNBG96611020345678`, spaced & unspaced), DE/FR/PL IBANs, corrupted check-digit IBANs, valid/invalid Luhn cards, JWT with valid JSON `"alg"` vs random 3-dot strings, OpenAI/GitHub/AWS secret tokens.
2. **Cyrillic, Overlap & Fixpoint Pipeline (`test_pipeline_and_fixpoint.py`):**
   - Bulgarian Art. 9 fixture: `"Пациентът Иван Георгиев (ЕГН 8001010008), ул. Шипка 14, София — диагноза инсулинозависим захарен диабет."` → asserts `BG_EGN`, `PERSON_NAME`, `POSTAL_ADDRESS`, `HEALTH_DATA` all detected, space before `[PERSON_1]` preserved (no SentencePiece `▁` space-eating), overall verdict = `route_local`, `rule_id = "eu_pii.art9_health.detected"`.
   - **Severity dominance on overlap:** `AUTH_SECRET` (`block`) overlapping a `POSTAL_ADDRESS` (`mask_and_forward`) → asserts verdict is `block`, never masked through.
   - **Fixpoint idempotency:** `assert gate.mask(gate.mask(text, sid), sid) == gate.mask(text, sid)` across 50 multilingual strings + multi-turn replay (`[PERSON_1]` stays `[PERSON_1]`, never `[ACCOUNT_1]`).
   - **Long-context windowing:** 1,800-token Cyrillic + German document with an EGN and health span placed across the token-512 boundary → caught via 128-token stride overlap.
3. **Fail-Closed & Hermes Middleware Regression (`test_fail_closed_and_hooks.py`):**
   - Missing model dir, truncated `.onnx` (SHA-256 mismatch), simulated `TimeoutError` (`ner_timeout_ms=1`), injected `RuntimeError` inside `onnx_ner`, and `route_local` with dead `127.0.0.1:9` port → **every single case** returns `block` (synthetic refusal in `llm_execution`, `{"action": "block"}` in `pre_tool_call`), **never invokes `next_call()`**, and writes `eu_pii.*.fail_closed` receipt.
   - **Anti-exfiltration re-hydration test:** `SessionVault` holds `[IBAN_1] -> BG80...`; simulated `pre_tool_call("web_search", {"query": "[IBAN_1]"})` leaves `[IBAN_1]` unexpanded.
   - **All 4 Hermes transports:** synthetic `block` responses pass `ChatCompletionsTransport`, `AnthropicTransport`, `ResponsesApiTransport`, and `BedrockTransport` `.validate_response()` + `.normalize_response()`.
4. **Zero-Leak Canary Gate (`test_zero_leak_receipts.py`):**
   - Feed unique canary secrets/PII (`CANARY_EGN="8001010008"`, `CANARY_NAME="Христо Ботев Тестов"`, `CANARY_KEY="sk-live-canary99887766554433221100"`). Assertnone of the canary substrings (nor raw SHA-256 unsalted hashes) appear anywhere in `receipts.jsonl`, `caplog.text`, `capsys` stdout/stderr, or returned `block` error strings.

### 7.2 Latency Benchmark & Release Gates (`scripts/gates.sh`)
All 5 gates must exit `0` (`&&`-chained) before tagging `v0.1.0` or opening a catalog PR:
1. `ruff check . && pytest -q` — 100% pass, `>=90%` line coverage on `tier1.py`, `gate.py`, `receipts.py`.
2. **Latency benchmark (`tests/bench_latency.py`, 200 mixed EN/BG/DE/FR agent payloads):**
   - Tier-1 only (secrets/checksums): **p95 <= 1.0 ms**
   - Full Tier-1 + Tier-2 INT8 ONNX (`<=256` tokens, warm session): **p95 <= 75 ms** on Apple Silicon (M1–M4) / **<= 150 ms** on 4-vCPU x86_64 (x86_64 value not measured here; 2× the Apple Silicon gate)
   - Full Tier-1 + Tier-2 (`1,024` tokens, 3 stride windows): **p95 <= 320 ms** on Apple Silicon
   - **Re-baselined after measurement (v0.1.0):** the draft gates (45 ms / 140 ms) were below the model's CPU floor. Measured on an Apple M4 Pro (`CPUExecutionProvider`, `bardsai-v1`): one warm `[1,512]` `session.run` p50 ≈ 87 ms, `[3,512]` p50 ≈ 250 ms; a padded 3-window batch is no faster than three single-window runs (0.97×) and slower when the tail window is padded, so `batch_size` defaults to 1. Bench steady state on this machine: `full_le_256` p95 ≈ 49–56 ms, `full_3windows` p50 ≈ 242 ms / p95 ≈ 266–280 ms (the 3-window gate was set to 320 ms: median + ~15 % headroom).
3. `hermes plugins doctor .` — clean isolated load & registration in temp `HERMES_HOME`.
4. `hermes plugins validate . --install-deps` — **0 failures, 0 undeclared capability mismatches, 0 private-import warnings, security scan `safe`/`caution`-clean**.
5. Zero-egress network proof: run full `pytest` suite (with cached model fixture) under a socket monkeypatch denying all `socket.connect` except `127.0.0.1` loopback mock server → **0 outbound socket attempts**.

---

## 8. Weekend Build Plan (5 Ordered Steps)

| Step | Time | Scope | Exact Exit Criterion |
|---|---|---|---|
| **Step 1: Model Fetch & ONNX I/O Verification** | Sat AM (2.5 h) | Scaffold `pyproject.toml`, `onnx_ner.py`, and `fetch-model`. Pull `bardsai/eu-pii-anonimization-multilang@ce15d8ff8bf2...`, record exact `config.json`/`tokenizer_config.json` SHA-256s, verify ONNX input tensor names (`A1`), and verify Cyrillic `▁` offset trimming (`A2`) + benchmark `bardsai-v1` vs `bardsai-v3` latency/F1 on 10 BG/DE/EN sentences. | `python -m eu_pii fetch-model` verifies all 4 SHA-256s; `onnx_ner.predict()` returns exact `text[start:end]` character slices on Bulgarian Cyrillic & >512-token inputs with zero `torch`/`transformers` installed. |
| **Step 2: Tier 1 Validators + Receipts** | Sat PM (2.5 h) | Implement `tier1.py` (BG EGN, IBAN mod-97, Luhn, JWT/secrets, email, phone, IP) and `receipts.py` (HMAC-salted `payload_sha256`, `0600` JSONL writer, rotation, strict field allowlist). | `pytest tests/test_tier1_validators.py tests/test_zero_leak_receipts.py` green; 0 timestamp false positives on EGN; Tier 1 p95 < 1 ms. |
| **Step 3: `PrivacyGate`, Fixpoint Masking & `SessionVault`** | Sat Eve (3 h) | Implement `gate.py` + `policy.example.yaml`: protected placeholder scan, severity-dominant overlap merge, right-to-left splicing, RAM-only LRU `SessionVault`, fail-closed timeout/error wrapper, and `route_local` loopback HTTP client. | `pytest tests/test_pipeline_and_fixpoint.py` green: `mask(mask(x)) == mask(x)`, Art. 9 routes local or fails closed to `block` when local server is down. |
| **Step 4: Hermes Plugin Wiring & CLI** | Sun AM (3 h) | Implement `plugin.yaml`, `__init__.py` (`pre_tool_call`, `llm_request`, `llm_execution`, `transform_llm_output(hold_stream=True)`, `pre_auxiliary_call`, session cleanup, 4-transport synthetic refusals), and `cli.py` (`status`, `fetch-model`, `test`, `receipts`). | `pytest tests/test_fail_closed_and_hooks.py` green (including middleware exception-trap test + tool re-hydration anti-exfiltration test); `hermes eu-pii status` & `hermes eu-pii test` work live in symlinked `~/.hermes/plugins/eu-pii`. |
| **Step 5: Release Gates, Docs & Catalog PR Prep** | Sun PM (2 h) | Run `bench_latency.py`, write crisp `README.md` (with mandatory catalog `Disclosure` block naming `plugin-data/eu-pii/` writes and explicit `fetch-model` HF download + `local_base_url` traffic), tag commit, prepare `plugin-catalog/eu-pii.yaml` pinned to full 40-char SHA. | `hermes plugins doctor .` + `hermes plugins validate . --install-deps` pass with 0 errors and 0 private-import warnings; 60-second terminal demo recorded. |