# Backend Integration

`polars-nlp` now exposes a backend-friendly session layer so the parser and executor can sit behind any web framework without dragging in the CLI or Rich output code.

## Core API

```python
from polars_nlp import DataChatSession

session = DataChatSession.from_csv("sales.csv")
response = session.ask("average annual revenue for west")

print(response.message)
print(response.preview_rows)
```

`response.to_dict()` returns JSON-friendly data:

- `message`
- `row_count`
- `columns`
- `preview_rows`
- `source_name`

Use `response.to_dict(include_audit=True)` when you also want the IR, resolved columns, and generated Polars code.

## Session Behavior

`DataChatSession` keeps the last successful `QueryPlan`, so refinement prompts work naturally:

```python
session.ask("in Seattle")
session.ask("now over 100000")
```

Reset the conversation with:

```python
session.reset()
```

Or step back one query with:

```python
session.undo()
```

## Loading Data

Use `DataChatSession.from_csv(...)` for CSV-backed flows or `DataChatSession.from_dataframe(...)` when your backend already has a Polars DataFrame in memory.

Under the hood, `DatasetContext`:

- loads the DataFrame
- profiles column roles such as `money`, `location`, `age`, or `event_time`
- records sample values for better bare-value matching

## Suggested Backend Shapes

- Flask/FastAPI/Django: store one `DataChatSession` per browser session or request-scoped conversation.
- Worker/queue demos: create a session per job and serialize `response.to_dict()`.
- Embedded notebook tools: reuse one session object and call `ask(...)` repeatedly.

## Current Gaps

- Projection semantics are still narrow for questions like `what cities do we have?`
- High-cardinality text columns may need smarter bounded sampling
- Multi-user dashboard persistence is intentionally minimal for demo use
