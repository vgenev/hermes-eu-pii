# Step 1 — Model fetch & ONNX I/O verification (measured 2026-12-20)

All facts below were measured on this machine with `onnxruntime`, `tokenizers` and `numpy`
(no `torch`, no `transformers`).

## A1 — ONNX input / output tensors (VERIFIED)

`onnx/model_quantized.onnx` for `bardsai/eu-pii-anonimization-multilang@ce15d8ff8bf2161ab0c04f3346ff951f5dae72d4`:

| tensor | type | shape |
|---|---|---|
| `input_ids` | `tensor(int64)` | `[batch_size, sequence_length]` |
| `attention_mask` | `tensor(int64)` | `[batch_size, sequence_length]` |
| `logits` (output) | `tensor(float)` | `[batch_size, sequence_length, 69]` |

- **No `token_type_ids` input.** Feed only `input_ids` + `attention_mask`. (Code should still
  check `sess.get_inputs()` and feed zeroed `token_type_ids` iff present.)
- Cold session load: ~1.2 s. One 33-token inference: ~0.14 s (first run, cold).
- `config.json`: `id2label` has 69 entries (`0..68`), `max_position_embeddings = 514`,
  `vocab_size = 250002`, `XLMRobertaForTokenClassification`.
- `B-PERSON_ALIAS` and `B-CONTACT_HANDLE` exist with **no `I-` counterpart**; the decoder must
  pool `B-`/`I-` per base class without assuming symmetric label ids.

## A2 — Pinned file digests (VERIFIED, SHA-256)

`bardsai/eu-pii-anonimization-multilang` @ `ce15d8ff8bf2161ab0c04f3346ff951f5dae72d4` (`bardsai-v1`):

| path | bytes | sha256 |
|---|---|---|
| `config.json` | 4979 | `33424b38df39e6df478e73b5fee6790367a8fffb45befb911b8d83d49793b3dd` |
| `tokenizer_config.json` | 314 | `c019e3e4f7f901adf680dde303c7d964de86675a13e089bcc0f614d3fce75333` |
| `tokenizer.json` | 16781584 | `2464f9721707cb3d5edcf9a3d73454b13e8a7b3bb8fdba94b3de3d843f30e946` |
| `onnx/model_quantized.onnx` | 278736360 | `8c9f555c743ed14eb7e505ff9d9c7785775a1671fd14031af33f424de8bd0e7b` |

`bardsai/eu-pii-anonimization-multilang-v3` @ `091984b5fbce4c161abc4776ed0f4e3206e1b374` (`bardsai-v3`):

| path | bytes | sha256 |
|---|---|---|
| `config.json` | 6415 | `9f34718817db63125b1dcd85b0b6923381ea7c443802675e81dd163d1f12b06c` |
| `tokenizer_config.json` | 573 | `02055b886266b1a475bc324da83e273fe96e4974002f9d970f26e94aa73e5885` |
| `tokenizer.json` | 34363188 | `609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f` |
| `onnx/model_quantized.onnx` | 308593401 | `762c851fd948915cc40c5b226f0c8d19dd3a48064a171368fbc56ba97a8d1ce5` |

- v3 is **ModernBERT**: `model_type = modernbert`, 75 labels (37 base classes), 
  `max_position_embeddings = 8192`, `vocab_size = 256000`. Its tokenizer offsets are
  byte/char-based too, but do not assume XLM-R specifics for v3; the same
  `OnnxNerDetector` must work for both (read `id2label` and `model_type` from `config.json`).

## Tokenizer offset observations (VERIFIED)

`tokenizers.Tokenizer.from_file("tokenizer.json")` returns Unicode codepoint offsets that
slice the original Python `str` directly (Cyrillic safe):

```
"Пациентът Иван Георгиев (ЕГН 8001010008), ..."
('▁Иван', (10, 14)) -> text[10:14] == 'Иван'
```

- Metaspace `▁` may or may not include the preceding space in the returned offset depending on
  the token; keep the defensive trim `while start < end - 1 and text[start].isspace(): start += 1`.

## Reference sample output (bardsai-v1, quantized ONNX)

Input:
`Пациентът Иван Георгиев (ЕГН 8001010008), ул. Шипка 14, София — диагноза инсулинозависим захарен диабет.`

Token labels (argmax): `B-PERSON_NAME` (Иван) `I-PERSON_NAME` (Георгиев);
`B-PERSON_IDENTIFIER` on `8001010008`; `B-LOCATION` on `ул. Шипка 14` and `София`;
`B-HEALTH_DATA` on `инсулинозависим захарен диабет` (probabilities > 0.99).

## Local artifact cache used by the build

The local build cache (under `$EU_PII_MODEL_BASE`, default
`<HERMES_HOME>/plugin-data/eu-pii/models`) holds the four verified `bardsai-v1` files
(`config.json`, `tokenizer_config.json`, `tokenizer.json`, `model_quantized.onnx`).
Tests point at it through `EU_PII_MODEL_DIR`; production resolves
`<plugin data dir>/models/<revision[:12]>/`.
