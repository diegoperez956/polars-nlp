# polars-nlp Project Plan

## Current Snapshot

- MVP is complete and green.
- Compound `AND` / `OR` filter expressions now work across direct filters, filtered aggregations, and session refinement.
- CSV-backed datasets now load through `DatasetContext`, with semantic profiling and conversational answers exposed through `DataChatSession`.
- A lightweight browser dashboard is available for demo chat flows without adding an LLM dependency.
- Local quality gate: `pytest -q` and `ruff check src tests`.

## Next Milestones

- Broaden projection semantics so prompts like `what cities do we have?` can return a targeted result instead of a generic table.
- Add friendlier parse errors for greetings, empty conversational turns, and unsupported multi-step requests.
- Add more backend examples so Flask/FastAPI/Django integration is copy-paste simple.
- Document the grammar and IR with concrete examples for contributors.
- Decide whether boolean grouping should grow to support parentheses and explicit `not (...)`.

## GitHub-Friendly Workflow

- Branch naming:
  - `codex/semantic-chat`
  - `codex/friendly-errors`
  - `codex/dashboard-shell`
  - `codex/docs-and-examples`
- PR sizing:
  - Keep parser/IR changes isolated from CLI/docs when possible.
  - Add tests in the same PR as every grammar or compiler change.
- Merge order:
  1. `codex/semantic-chat`
  2. `codex/friendly-errors`
  3. `codex/dashboard-shell`
  4. `codex/docs-and-examples`

## Parallel Tracks

- Track A: CLI + docs + UX polish
  - Owns `src/polars_nlp/cli.py`, formatting/help text, README/docs, examples.
- Track B: IR + parser + ambiguity handling
  - Owns `src/polars_nlp/ir/`, `src/polars_nlp/parser/`, `src/polars_nlp/schema/`.
- Track C: compiler + execution + tests
  - Owns `src/polars_nlp/compiler/`, `src/polars_nlp/executor/`, `tests/`.
- Track D: dashboard adapters
  - Owns `src/polars_nlp/service/`, `src/polars_nlp/web/`, backend integration examples.

## Coordination Notes

- Land Track B before any Track C work that depends on new IR nodes.
- Rebase Track A and Track D after parser keyword changes so help text examples stay accurate.
- Preserve deterministic behavior: every new natural-language pattern should map to auditable IR, not hidden heuristics.

## Risks To Watch

- Grammar ambiguity will climb quickly if conversational aliases are added without tightening terminals.
- String-value inference can become misleading on very high-cardinality text columns unless sampling stays bounded and explicit.
- Session refinement semantics need to stay predictable as filter trees become more expressive.
