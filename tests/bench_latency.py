"""Latency benchmark for DESIGN §7.2.

200 seeded EN/BG/DE/FR agent payloads (about 10% at ~1024 tokens). No network.
``warm()`` compiles the max-token ONNX shape, then one untimed pass scans every
payload. The printed numbers are the second pass (steady state), measured with
``time.perf_counter``. Exits 0 only when every gate passes. Gates are the
re-baselined DESIGN §7.2 values (75 ms / 150 ms / 240 ms).

    env -u PYTHONPATH python tests/bench_latency.py

Importable from pytest (``run_benchmark``); the timed run happens only when
called, not at import.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

SEED = 20261220
PAYLOADS = 200
LONG_EVERY = 10
MAX_TOKENS = 512
STRIDE = 128
SHORT_LO = 30
SHORT_HI = 256
LONG_LO = 960
LONG_HI = 1088
# DESIGN §7.2 (re-baselined on measured CPU floor): <=256-token full scan.
# Apple Silicon is 75 ms; 4-vCPU x86_64 is 150 ms (not measured here; 2x the Apple gate).
SHORT_GATE_APPLE_MS = 75.0
SHORT_GATE_X86_MS = 150.0
LONG_GATE_MS = 240.0
TIER1_GATE_MS = 1.0

_LANGS = ("en", "bg", "de", "fr")

# Agent-like sentences. A few short payloads also get one fictional contact line
# (example.com, 555, a published test IBAN) so the checksum scanners run.
_SENTENCES: dict[str, tuple[str, ...]] = {
    "en": (
        "Please summarize the support ticket and draft a reply the customer can forward.",
        "The worker restarted after the health check failed. Pull the last fifty log lines.",
        "Move the meeting notes into the project channel before standup.",
        "Check whether the invoice export finished and which rows were skipped.",
        "The browser session timed out on the settings page. Retry the save once.",
        "Compare the staging deploy with yesterday's build and list the config diffs.",
        "User asked for a status update on the billing reconciliation job.",
        "Write a short handoff for the next on-call: what failed, what was retried, what is still open.",
    ),
    "bg": (
        "Обобщи заявката и подготви кратък отговор, който клиентът да препрати.",
        "Услугата се рестартира след проверката. Покажи последните редове от дневника.",
        "Премести бележките в канала на проекта преди срещата.",
        "Провери дали износът е приключил и кои редове са пропуснати.",
        "Сесията изтече на страницата с настройки. Опитай записа още веднъж.",
        "Сравни staging изданието с вчерашната компилация и изброи разликите.",
        "Потребителят иска кратък статус за задачата по сверяване на фактурите.",
        "Напиши кратко предаване за следващия дежурен: какво се провали и какво още е отворено.",
    ),
    "de": (
        "Bitte fasse das Ticket zusammen und schreibe eine Antwort, die der Kunde weiterleiten kann.",
        "Der Worker ist nach dem Healthcheck neu gestartet. Zeig die letzten Logzeilen.",
        "Verschiebe die Notizen in den Projektkanal vor dem Standup.",
        "Pruefe ob der Export fertig ist und welche Zeilen uebersprungen wurden.",
        "Die Sitzung ist auf der Einstellungsseite abgelaufen. Versuch den Speichern noch einmal.",
        "Vergleiche das Staging-Deploy mit dem Build von gestern und liste die Unterschiede.",
        "Die Nutzerin will ein kurzes Update zum Abgleich der Rechnungen.",
        "Schreibe eine kurze Uebergabe: was fehlschlug, was wiederholt wurde, was noch offen ist.",
    ),
    "fr": (
        "Resume le ticket et prepare une reponse que le client pourra transferer.",
        "Le worker a redemarre apres le controle de sante. Montre les dernieres lignes du journal.",
        "Deplace les notes dans le canal du projet avant la reunion.",
        "Verifie si l'export est termine et quelles lignes ont ete ignorees.",
        "La session a expire sur la page des reglages. Reessaie l'enregistrement une fois.",
        "Compare le deploiement de staging avec la compilation d'hier et liste les differences.",
        "L'utilisateur demande un point d'avancement sur le rapprochement des factures.",
        "Redige une courte passation: ce qui a echoue, ce qui a ete reessaye, ce qui reste ouvert.",
    ),
}

_CONTACT: dict[str, str] = {
    "en": "Sandbox contact ada.lane@example.com or +1 202 555 0142, ledger BG80 BNBG 9661 1020 3456 78.",
    "bg": "Тестов контакт ada.lane@example.com или +1 202 555 0142, сметка BG80 BNBG 9661 1020 3456 78.",
    "de": "Testkontakt ada.lane@example.com oder +1 202 555 0142, Konto BG80 BNBG 9661 1020 3456 78.",
    "fr": "Contact de test ada.lane@example.com ou +1 202 555 0142, compte BG80 BNBG 9661 1020 3456 78.",
}


@dataclass(frozen=True)
class Payload:
    text: str
    lang: str
    tokens: int
    windows: int


def _ensure_package() -> None:
    name = "eu_pii"
    if name in sys.modules:
        return
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        name, root / "__init__.py", submodule_search_locations=[str(root)]
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the eu_pii package")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def _model_dir() -> Path:
    raw = os.environ.get("EU_PII_MODEL_DIR")
    if raw:
        return Path(raw)
    return Path.home() / ".hermes" / "plugin-data" / "eu-pii" / "models" / "ce15d8ff8bf2"


def _short_gate_ms() -> float:
    machine = platform.machine().lower()
    if machine in {"arm64", "aarch64"}:
        return SHORT_GATE_APPLE_MS
    return SHORT_GATE_X86_MS


def _percentile(samples: list[float], pct: float) -> float:
    """Linear percentile. ``pct`` is 50, 95, or 99."""
    if not samples:
        raise ValueError("no samples")
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _token_len(tokenizer: Any, text: str) -> int:
    tokenizer.no_truncation()
    return len(tokenizer.encode(text).ids)


def _window_count(tokenizer: Any, text: str) -> int:
    tokenizer.enable_truncation(max_length=MAX_TOKENS, stride=STRIDE)
    encoding = tokenizer.encode(text)
    return 1 + len(encoding.overflowing)


def _text_near(rng: random.Random, lang: str, target: int, tokenizer: Any) -> str:
    pool = _SENTENCES[lang]
    chunks: list[str] = []
    text = ""
    while _token_len(tokenizer, text) < target:
        chunks.append(pool[rng.randrange(len(pool))])
        text = " ".join(chunks)
        if len(chunks) > 400:
            break
    low = 1
    high = len(text)
    best = text
    best_gap = abs(_token_len(tokenizer, text) - target)
    while low <= high:
        mid = (low + high) // 2
        piece = text[:mid].rstrip()
        if len(piece) < 12:
            low = mid + 1
            continue
        count = _token_len(tokenizer, piece)
        gap = abs(count - target)
        if gap < best_gap:
            best = piece
            best_gap = gap
        if count < target:
            low = mid + 1
        elif count > target:
            high = mid - 1
        else:
            return piece
    return best


def _clamp(text: str, tokenizer: Any, lo: int, hi: int) -> str:
    count = _token_len(tokenizer, text)
    if lo <= count <= hi:
        return text
    if count < lo:
        base = text
        while _token_len(tokenizer, text) < lo and len(text) < 200_000:
            text = text + " " + base
    low = 1
    high = len(text)
    best = text[: max(12, len(text) // 2)].rstrip()
    while low <= high:
        mid = (low + high) // 2
        piece = text[:mid].rstrip()
        if len(piece) < 8:
            low = mid + 1
            continue
        count = _token_len(tokenizer, piece)
        if count <= hi:
            best = piece
            low = mid + 1
        else:
            high = mid - 1
    return best


def build_payloads(tokenizer: Any, *, n: int = PAYLOADS, seed: int = SEED) -> list[Payload]:
    """Deterministic mixed corpus. About one in ten texts is a ~1024-token document."""
    rng = random.Random(seed)
    payloads: list[Payload] = []
    for index in range(n):
        lang = _LANGS[index % len(_LANGS)]
        long = index % LONG_EVERY == LONG_EVERY - 1
        if long:
            target = rng.randint(LONG_LO, LONG_HI)
            text = _clamp(_text_near(rng, lang, target, tokenizer), tokenizer, LONG_LO, LONG_HI + 64)
            windows = _window_count(tokenizer, text)
            bump = 0
            while windows < 3 and bump < 8:
                target += 128
                text = _clamp(_text_near(rng, lang, target, tokenizer), tokenizer, target - 32, target + 64)
                windows = _window_count(tokenizer, text)
                bump += 1
        else:
            roll = rng.random()
            if roll < 0.55:
                target = rng.randint(SHORT_LO, 90)
            elif roll < 0.85:
                target = rng.randint(91, 160)
            else:
                target = rng.randint(161, SHORT_HI)
            text = _clamp(_text_near(rng, lang, target, tokenizer), tokenizer, SHORT_LO, SHORT_HI)
            if index % 5 == 0:
                with_contact = text + " " + _CONTACT[lang]
                contact_tokens = _token_len(tokenizer, with_contact)
                if SHORT_LO <= contact_tokens <= SHORT_HI:
                    text = with_contact
            windows = _window_count(tokenizer, text)
        tokens = _token_len(tokenizer, text)
        payloads.append(Payload(text, lang, tokens, windows))
    return payloads


def _time_ms(fn: Callable[[], None]) -> float:
    start = time.perf_counter()
    fn()
    return (time.perf_counter() - start) * 1000.0


def _row(case: str, samples: list[float], gate_ms: float) -> tuple[str, bool]:
    if not samples:
        line = f"{case:<22} {0:>5} {'n/a':>8} {'n/a':>8} {'n/a':>8} {f'p95<={gate_ms:g}':>12} {'FAIL':>6}"
        return line, False
    p50 = _percentile(samples, 50)
    p95 = _percentile(samples, 95)
    p99 = _percentile(samples, 99)
    ok = p95 <= gate_ms
    status = "PASS" if ok else "FAIL"
    line = (
        f"{case:<22} {len(samples):>5} {p50:8.3f} {p95:8.3f} {p99:8.3f} "
        f"{f'p95<={gate_ms:g}':>12} {status:>6}"
    )
    return line, ok


def run_benchmark() -> int:
    """Print the latency table and return 0 when every gate passes, else 1."""
    _ensure_package()
    from tokenizers import Tokenizer

    from eu_pii.onnx_ner import OnnxNerDetector
    from eu_pii.tier1 import find_spans

    model_dir = _model_dir()
    ready = (model_dir / "model_quantized.onnx").is_file() and (model_dir / "tokenizer.json").is_file()
    short_gate = _short_gate_ms()
    print(
        f"eu-pii latency  seed={SEED} payloads={PAYLOADS} machine={platform.machine()} "
        f"short_gate_ms={short_gate:g} long_gate_ms={LONG_GATE_MS:g}",
        flush=True,
    )
    header = f"{'case':<22} {'n':>5} {'p50_ms':>8} {'p95_ms':>8} {'p99_ms':>8} {'gate':>12} {'status':>6}"
    print(header, flush=True)
    if not ready:
        print(f"model dir is missing or incomplete: {model_dir}", flush=True)
        for case, gate in (
            ("tier1_all", TIER1_GATE_MS),
            ("full_le_256", short_gate),
            ("full_3windows", LONG_GATE_MS),
        ):
            line, _ok = _row(case, [], gate)
            print(line, flush=True)
        print("FAIL: benchmark needs the verified bardsai-v1 model on disk", flush=True)
        return 1

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    payloads = build_payloads(tokenizer)
    short = [item for item in payloads if item.tokens <= SHORT_HI]
    long = [item for item in payloads if item.windows >= 3]
    counts = {lang: sum(1 for item in payloads if item.lang == lang) for lang in _LANGS}
    print(
        "corpus "
        + " ".join(f"{lang}={counts[lang]}" for lang in _LANGS)
        + f" le256={len(short)} windows>=3={len(long)}",
        flush=True,
    )

    # One cheap pass settles the regex caches. Tier 1 is timed before ONNX so a
    # long inference run does not move the sub-millisecond numbers.
    for item in payloads:
        find_spans(item.text)
    tier1_samples: list[float] = []
    for item in payloads:
        text = item.text
        tier1_samples.append(_time_ms(lambda text=text: find_spans(text)))

    # warm() compiles the max-token shape. The untimed detect pass compiles the
    # other lengths this corpus actually uses. Timed samples are the next pass.
    # A high timeout records a slow scan as a number; the gates are unchanged.
    print("warmup: compiling token shapes", flush=True)
    detector = OnnxNerDetector(model_dir, timeout_ms=60_000).warm()
    for item in payloads:
        detector.detect(item.text)

    short_samples: list[float] = []
    for item in short:
        text = item.text
        short_samples.append(_time_ms(lambda text=text: (find_spans(text), detector.detect(text))))
    long_samples: list[float] = []
    for item in long:
        text = item.text
        long_samples.append(_time_ms(lambda text=text: (find_spans(text), detector.detect(text))))

    rows = (
        ("tier1_all", tier1_samples, TIER1_GATE_MS),
        ("full_le_256", short_samples, short_gate),
        ("full_3windows", long_samples, LONG_GATE_MS),
    )
    failed: list[str] = []
    for case, samples, gate in rows:
        line, ok = _row(case, samples, gate)
        print(line, flush=True)
        if not ok:
            if samples:
                failed.append(f"{case} p95={_percentile(samples, 95):.3f} ms > {gate:g} ms")
            else:
                failed.append(f"{case} has no samples")
    if failed:
        print("FAIL gate left at spec: " + "; ".join(failed), flush=True)
        return 1
    print("PASS", flush=True)
    return 0


def main() -> None:
    raise SystemExit(run_benchmark())


if __name__ == "__main__":
    main()
