# polars-nlp Project Plan

## Current Snapshot

- MVP is complete and green.
- Compound `AND` / `OR` filter expressions now work across direct filters, filtered aggregations, and session refinement.
- Local quality gate: `pytest -q` and `ruff check src tests`.

## Next Milestones

- Improve string-value inference so bare values like `for New York` can resolve to `city` instead of defaulting to the first non-name string column.
- Add friendlier parse errors for greetings, empty conversational turns, and unsupported multi-step requests.
- Support file-backed datasets instead of only the bundled demo DataFrame.
- Document the grammar and IR with concrete examples for contributors.
- Decide whether boolean grouping should grow to support parentheses and explicit `not (...)`.

## GitHub-Friendly Workflow

- Branch naming:
  - `codex/value-inference`
  - `codex/friendly-errors`
  - `codex/file-loading`
  - `codex/docs-and-examples`
- PR sizing:
  - Keep parser/IR changes isolated from CLI/docs when possible.
  - Add tests in the same PR as every grammar or compiler change.
- Merge order:
  1. `codex/value-inference`
  2. `codex/friendly-errors`
  3. `codex/file-loading`
  4. `codex/docs-and-examples`

## Parallel Tracks

- Track A: CLI + docs + UX polish
  - Owns `src/polars_nlp/cli.py`, formatting/help text, README/docs, examples.
- Track B: IR + parser + ambiguity handling
  - Owns `src/polars_nlp/ir/`, `src/polars_nlp/parser/`, `src/polars_nlp/schema/`.
- Track C: compiler + execution + tests
  - Owns `src/polars_nlp/compiler/`, `src/polars_nlp/executor/`, `tests/`.

## Coordination Notes

- Land Track B before any Track C work that depends on new IR nodes.
- Rebase Track A after parser keyword changes so help text examples stay accurate.
- Preserve deterministic behavior: every new natural-language pattern should map to auditable IR, not hidden heuristics.

## Risks To Watch

- Grammar ambiguity will climb quickly if conversational aliases are added without tightening terminals.
- String-value inference can become misleading without schema-aware value hints or optional sample-data inspection.
- Session refinement semantics need to stay predictable as filter trees become more expressive.
