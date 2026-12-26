## EU PII Gate (Beta v0.1) — One Setup Step Left

This is an early **v0.1 beta** release. `eu-pii` runs in **`enforce`** mode by default (fail-closed) and does **not** download model weights silently on import or install.

### 1. Download the local ONNX model (~295 MB, SHA-256 verified)

```bash
hermes eu-pii fetch-model
```

Or click **Download Model** in Desktop (`EU PII: No model` chip in the bottom-right status bar → **Download Model**).

### 2. Optional: configure a local endpoint for `route_local` (GDPR Art. 9)

```bash
hermes eu-pii config set local_base_url http://127.0.0.1:18090/v1
hermes eu-pii config set local_model <your-local-model>
```

### 3. Optional: tune false positives in `observe` mode first

Switch from `Enforce` to `Observe` in the status-bar shield chip (or `hermes eu-pii config set gate_mode observe`), inspect `hermes eu-pii receipts`, then switch back to `enforce`.
