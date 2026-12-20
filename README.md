# eu-pii

> Local, zero-egress EU PII & secret privacy gate for Hermes Agent (v0.1.0).

**Status:** scaffold in progress — full README is written in Step 5 of `docs/DESIGN-v0.1.md`.

- Spec: [`docs/DESIGN-v0.1.md`](docs/DESIGN-v0.1.md)
- Measured model facts: [`docs/STEP1-VERIFICATION.md`](docs/STEP1-VERIFICATION.md)

Dev environment (this checkout):

```bash
env -u PYTHONPATH <HOME>/hermes-eu-pii/.venv/bin/python -m pytest -q
env -u PYTHONPATH <HOME>/hermes-eu-pii/.venv/bin/python -m ruff check .
```

(The `env -u PYTHONPATH` is required on Val's Mac: the Hermes runtime exports a Python 3.14
site-packages path that breaks the 3.13 project venv if inherited.)
