# Contributing

Thanks for your interest in `vocalis`! Contributions of all sizes are welcome —
bug reports, docs fixes, new examples, and features.

## Development setup

```bash
git clone https://github.com/lauralong78/vocalis.git
cd vocalis
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,neural]"
pre-commit install
```

## Before you push

Run the same checks CI runs:

```bash
bash scripts/lint.sh
# or individually:
ruff check . && ruff format --check . && mypy && pytest
```

The neural model tests need `torch`; they skip automatically if it is not
installed, so the core suite stays fast.

## Guidelines

- Keep commits small and focused — one concern per commit.
- Add or update tests alongside code changes.
- Public functions get type hints and a short docstring.
- Match the existing style; `ruff format` is the source of truth.
- Update the docs and `CHANGELOG.md` for user-facing changes.

## Reporting bugs

Open an issue with a minimal reproduction, your `vocalis` and Python versions,
and the audio config if it is relevant.
