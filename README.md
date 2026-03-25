# polars-nlp

[![CI](https://github.com/diegoperez956/polars-nlp/actions/workflows/ci.yml/badge.svg)](https://github.com/diegoperez956/polars-nlp/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

`polars-nlp` is a schema-aware conversational analytics layer for Polars DataFrames and CSVs.

The project is intentionally narrow: it parses constrained analytical English into an auditable intermediate representation, compiles that plan into Polars operations, executes it locally, and can answer in a conversational style without requiring an external model.

There is no runtime LLM dependency.

## Why This Exists

Most "natural language to data" tools trade away determinism, auditability, or local execution.

This project takes the opposite approach:

- local-first
- deterministic parsing
- schema-aware resolution
- auditable execution
- explainable output
- narrow scope, strong behavior

## Current Status

This repository now supports conversational querying over the bundled demo dataset or arbitrary CSV files, with a reusable service API and a lightweight browser dashboard.

What works well today:

- aggregation queries such as `average age`
- grouped queries such as `average age by ethnicity`
- sorting, limits, and unique-value inspection
- temporal, comparison, range, and location filters
- conversational phrasing like `who is the oldest?`
- boolean filters such as `in New York and over 30`
- filtered aggregations such as `average salary for Hispanic in Houston over 30`
- session refinement with `now ...`
- CSV loading with schema/value profiling
- conversational answers by default, with audit output behind `--verbose`
- a small HTML chat dashboard for demos

## Example

```bash
polars-nlp query --csv sales.csv "average annual revenue for west"
```

The CLI answers conversationally by default and shows a small preview table. Add `--verbose` when you want the resolved schema entities, IR, and generated Polars code.

## Quick Start

### Requirements

- Python 3.12+

### Installation

```bash
git clone https://github.com/diegoperez956/polars-nlp.git
cd polars-nlp

python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

### Run the CLI

```bash
polars-nlp query "average age by ethnicity"
polars-nlp query --csv ./data/sales.csv "average annual revenue for west"
polars-nlp repl --csv ./data/sales.csv
polars-nlp dashboard --csv ./data/sales.csv
```

### Embed In A Backend

```python
from polars_nlp import DataChatSession

session = DataChatSession.from_csv("sales.csv")
response = session.ask("average annual revenue for west")

print(response.message)
print(response.preview_rows)
```

`DataChatSession` is the backend-friendly layer. It keeps conversational session state for refinements like `now only rows after 2024-01-01` and returns JSON-friendly preview rows you can hand to any web framework.

### Run Quality Checks

```bash
pytest -q
ruff check src tests
```

## Supported Query Patterns

Representative examples:

- `average age`
- `average age by ethnicity`
- `count by city`
- `top 5 oldest people`
- `sort by age descending`
- `unique last names`
- `rows after 2000-01-01`
- `rows where ethnicity equals Hispanic`
- `over 30`
- `age between 25 and 35`
- `people in New York`
- `people in New York and over 30`
- `people in New York or from Chicago`
- `born after 1990`
- `most common city`
- `average salary for Hispanic people`
- `average salary for Hispanic in Houston over 30`
- `now only rows after 2024-01-01`

## Architecture

High-level execution flow:

```text
User Input
  -> DatasetContext (CSV/DataFrame loading)
  -> SchemaInfo profiling
  -> Normalizer
  -> Lark Parser
  -> Schema Resolver + value inference
  -> IR (QueryPlan)
  -> Polars Compiler + Code Printer
  -> Executor
  -> DataChatSession / CLI / dashboard
```

Key design decisions:

- Lark is used instead of a general NLP stack because the language is intentionally constrained.
- Column references are resolved against schema metadata with deterministic heuristics and fuzzy matching.
- The IR is the contract between parsing and execution.
- Generated Polars code is shown to the user for inspection, not hidden.

For a deeper system walkthrough, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Project Layout

```text
src/polars_nlp/
  cli.py                Typer CLI entrypoints
  data/                 CSV loading and dataset context
  parser/               Normalization, grammar, parse-tree transformation
  schema/               Schema metadata and column resolution
  ir/                   Intermediate representation and serialization
  compiler/             IR -> Polars LazyFrame + code printer
  executor/             Query execution and result packaging
  service/              Backend-friendly chat/session API
  web/                  Lightweight browser dashboard
  demo/                 Bundled demo dataset

tests/
  Parser, compiler, resolver, conversational, and end-to-end tests

scripts/
  new-worktree.sh       Create codex/* git worktrees for focused parallel work
```

## Development Workflow

### Local Development

```bash
source .venv/bin/activate
pytest -q
ruff check src tests
```

### Suggested Branching

- Keep parser / IR changes isolated from CLI or docs changes when possible.
- Add tests in the same change as every grammar or compiler update.
- Prefer small PRs that preserve deterministic behavior.

### Worktrees

This repo includes a helper for spinning up focused parallel branches:

```bash
bash scripts/new-worktree.sh value-inference
```

That creates a new worktree on a branch like `codex/value-inference`.

## Testing Strategy

The test suite is organized around behavior, not just implementation details:

- parser tests for normalization, grammar coverage, and IR shape
- resolver tests for exact, normalized, and fuzzy column matching
- compiler tests for IR -> Polars translation
- conversational tests for natural-language phrasing
- end-to-end tests for user-visible behavior against the demo dataset

## Limitations

Current constraints are intentional or still open:

- no joins or window functions
- no parentheses in boolean filter expressions
- no explicit grouped `not (...)` logic
- some bare string-value inference is still heuristic
- projection semantics for free-form questions are still intentionally narrow
- value inference is heuristic and strongest when categories or locations are visible in the CSV

## Roadmap

Near-term priorities:

- improve string-value inference
- add friendlier parse errors for unsupported phrasing
- broaden projection semantics so questions like `what cities do we have?` can return a better targeted result
- expand contributor docs and examples

See [TODO.md](TODO.md) for the current working plan.

## Contributing

Contributions are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) for setup, expectations, and workflow notes.

## Repository Hygiene

Local AI / assistant artifacts are intentionally kept out of version control. See [AGENTS.md](AGENTS.md) and [.gitignore](.gitignore) for the repo-level policy.

## License

Released under the [MIT License](LICENSE).
