# Contributing

Thanks for contributing to `polars-nlp`.

The project is intentionally narrow and deterministic. Please optimize for clarity, auditability, and test coverage over feature sprawl.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Core Expectations

- keep the project local-first
- do not introduce runtime LLM dependencies
- prefer deterministic grammar and IR changes over opaque heuristics
- add tests with every parser, resolver, compiler, or executor change
- keep the CLI output explainable and auditable

## Typical Workflow

```bash
source .venv/bin/activate
pytest -q
ruff check src tests
```

## Branching

Preferred branch naming:

- `codex/<focus-area>`
- `feature/<focus-area>`
- `fix/<focus-area>`

Keep parser / IR changes separate from docs-only or CLI-only changes where possible.

## Git Worktrees

For parallel work, this repository includes a helper:

```bash
bash scripts/new-worktree.sh parser-cleanup
```

That creates a new worktree on a branch like `codex/parser-cleanup`.

## Where To Start

- `README.md` for project overview
- `docs/ARCHITECTURE.md` for system structure
- `TODO.md` for current roadmap
- `AGENTS.md` for repository automation and assistant hygiene rules
