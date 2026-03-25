# Architecture

This document describes the current architecture of `polars-nlp`.

## Overview

The system turns constrained analytical English into executable Polars queries.

```text
User Input
  -> normalize()
  -> Lark grammar parse
  -> QueryTransformer
  -> QueryPlan IR
  -> compile_plan()
  -> execute()
  -> Rich terminal output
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

Important files:

- `metadata.py`
- `resolver.py`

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

### Explainability Is A Feature

The CLI intentionally shows:

- what the system thinks the user meant
- which columns were resolved
- what the generated plan looks like
- what Polars code is being run

## Extension Points

Good next extension points:

- file-backed dataset loading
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
- [CONTRIBUTING](../CONTRIBUTING.md)
- [TODO](../TODO.md)
- [AGENTS](../AGENTS.md)
