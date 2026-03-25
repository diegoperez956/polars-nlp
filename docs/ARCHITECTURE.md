# Architecture

This document describes the current architecture of `polars-nlp`.

## Overview

The system turns constrained analytical English into executable Polars queries and wraps that engine in conversational interfaces.

```text
User Input
  -> DatasetContext.from_csv() / from_dataframe()
  -> SchemaInfo.from_dataframe()
  -> normalize()
  -> Lark grammar parse
  -> QueryTransformer
  -> QueryPlan IR
  -> compile_plan()
  -> execute()
  -> DataChatSession / CLI / dashboard output
```

## Major Components

### `parser/`

Responsibilities:

- normalize conversational phrasing into grammar-friendly text
- parse the normalized query with Lark
- transform the parse tree into IR

Important files:

- `normalizer.py`
- `grammar.py`
- `transformer.py`

### `schema/`

Responsibilities:

- inspect DataFrame schema metadata
- resolve user-provided column references against real columns
- provide fuzzy matching and ambiguity handling
- infer semantic roles such as `location`, `money`, `age`, and `event_time`
- map bare string values back to likely columns

Important files:

- `metadata.py`
- `resolver.py`

### `data/`

Responsibilities:

- load external CSV files with Polars
- build a `DatasetContext` containing the DataFrame and profiled schema

Important files:

- `context.py`

### `ir/`

Responsibilities:

- define the auditable internal contract between parsing and execution
- represent aggregations, filters, sorting, limits, grouping, and refinements

The IR is intentionally simple and serializable.

Important files:

- `nodes.py`
- `serializer.py`

### `compiler/`

Responsibilities:

- translate `QueryPlan` into Polars expressions
- produce a readable Polars code representation for audit output

Important files:

- `polars_compiler.py`
- `code_printer.py`

### `executor/`

Responsibilities:

- run compiled queries against a DataFrame
- package query, intent, resolved columns, serialized IR, generated code, and result preview

Important files:

- `engine.py`
- `formatter.py`

### `service/`

Responsibilities:

- expose a backend-friendly conversational session API
- manage refinement state independently of any one interface
- generate user-facing answers plus JSON-friendly preview rows

Important files:

- `chat.py`

### `web/`

Responsibilities:

- provide a lightweight browser dashboard for demos
- reuse `DataChatSession` instead of introducing a second execution path

Important files:

- `server.py`

### `demo/`

Responsibilities:

- provide a bundled DataFrame for local development and demos

## Design Principles

### Deterministic Over Magical

The parser should either:

- produce a clear plan
- or fail clearly

This is preferred over "maybe right" free-form interpretation.

### IR As The System Boundary

All interesting behavior should flow through the IR. That keeps the system:

- testable
- inspectable
- easy to reason about

### Explainability Is Optional But Preserved

The default experience is conversational, but the audit path is still available through `--verbose` or the service payload:

- what the system thinks the user meant
- which columns were resolved
- what the generated plan looks like
- what Polars code is being run

## Extension Points

Good next extension points:

- backend adapters around `DataChatSession`
- more precise string-value inference
- expanded boolean logic
- additional aggregation/query patterns

When extending behavior, prefer:

1. grammar update
2. transformer update
3. IR update if necessary
4. compiler update
5. tests for parser and execution behavior

## Risks

The main architectural risks are:

- grammar ambiguity from overly broad conversational aliases
- heuristic drift in schema/value inference
- feature growth that bypasses the IR and reduces auditability

## Related Docs

- [README](../README.md)
- [BACKEND_INTEGRATION](./BACKEND_INTEGRATION.md)
- [CONTRIBUTING](../CONTRIBUTING.md)
- [HANDOFF](./HANDOFF.md)
- [TODO](../TODO.md)
- [AGENTS](../AGENTS.md)
