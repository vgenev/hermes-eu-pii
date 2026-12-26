#!/usr/bin/env bash
# Release gate for eu-pii (DESIGN §7.2).
# Prints one table (step | status | seconds) and exits 1 if any step failed.
# Hermes steps are SKIP when `hermes` is not on PATH or SKIP_HERMES=1.
# Steps 1-3 unset PYTHONPATH and use the project venv when it is present
# (EU_PII_PYTHON overrides).

set -uo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

if [ -n "${EU_PII_PYTHON:-}" ] && [ -x "${EU_PII_PYTHON}" ]; then
  PY=$EU_PII_PYTHON
elif [ -x "${ROOT}/.venv/bin/python" ]; then
  PY=${ROOT}/.venv/bin/python
elif [ -x "${HOME}/hermes-eu-pii/.venv/bin/python" ]; then
  PY=${HOME}/hermes-eu-pii/.venv/bin/python
else
  PY=$(command -v python3 || true)
fi

if [ -z "${PY}" ]; then
  printf '%s\n' "gates: no python interpreter found" >&2
  exit 1
fi

names=()
statuses=()
seconds=()
failed=0
doctor_home=""

cleanup() {
  if [ -n "${doctor_home}" ]; then
    rm -rf "${doctor_home}"
  fi
}
trap cleanup EXIT

now_s() {
  env -u PYTHONPATH "$PY" -c 'import time; print(f"{time.perf_counter():.6f}")'
}

elapsed() {
  env -u PYTHONPATH "$PY" -c 'import sys; print(f"{float(sys.argv[2]) - float(sys.argv[1]):.2f}")' "$1" "$2"
}

run_step() {
  local name=$1
  shift
  local start end code dur
  start=$(now_s)
  "$@"
  code=$?
  end=$(now_s)
  dur=$(elapsed "$start" "$end")
  names+=("$name")
  seconds+=("$dur")
  if [ "$code" -eq 0 ]; then
    statuses+=(PASS)
  else
    statuses+=(FAIL)
    failed=1
  fi
}

skip_step() {
  names+=("$1")
  statuses+=(SKIP)
  seconds+=("0.00")
}

run_step "ruff check ." env -u PYTHONPATH "$PY" -m ruff check .
run_step "pytest -q" env -u PYTHONPATH "$PY" -m pytest -q
run_step "python tests/bench_latency.py" env -u PYTHONPATH "$PY" tests/bench_latency.py

if [ "${SKIP_HERMES:-}" = "1" ] || ! command -v hermes >/dev/null 2>&1; then
  if [ "${SKIP_HERMES:-}" = "1" ]; then
    printf '%s\n' "gates: SKIP hermes steps (SKIP_HERMES=1)" >&2
  else
    printf '%s\n' "gates: SKIP hermes steps (hermes not on PATH)" >&2
  fi
  skip_step "hermes plugins validate . --install-deps"
  skip_step "hermes plugins doctor ."
else
  run_step "hermes plugins validate . --install-deps" hermes plugins validate . --install-deps
  doctor_home=$(mktemp -d "${TMPDIR:-/tmp}/eu-pii-doctor.XXXXXX")
  run_step "hermes plugins doctor ." env HERMES_HOME="$doctor_home" hermes plugins doctor .
fi

printf '\n%-44s %-6s %8s\n' "step" "status" "seconds"
idx=0
while [ "$idx" -lt "${#names[@]}" ]; do
  printf '%-44s %-6s %8s\n' "${names[$idx]}" "${statuses[$idx]}" "${seconds[$idx]}"
  idx=$((idx + 1))
done

if [ "$failed" -ne 0 ]; then
  printf '%s\n' "overall FAIL"
  exit 1
fi
printf '%s\n' "overall PASS"
exit 0
