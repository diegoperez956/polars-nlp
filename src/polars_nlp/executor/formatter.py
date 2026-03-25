"""Terminal formatting helpers for conversational and audit output."""

from __future__ import annotations

import json

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from polars_nlp.executor.engine import QueryResult
from polars_nlp.service.chat import ChatResponse

console = Console()


def format_chat_response(response: ChatResponse, verbose: bool = False) -> None:
    """Print a conversational response and optionally the audit details."""
    console.print()
    console.print(Panel(response.message, title="Answer", border_style="cyan"))

    if response.preview_rows:
        console.print(_preview_table(response.columns, response.preview_rows))
    else:
        console.print(Panel("No rows to preview.", title="Preview", border_style="blue"))

    if verbose:
        _format_audit(response.result)

    console.print()


def format_result(result: QueryResult) -> None:
    """Backward-compatible audit formatter used for debugging."""
    console.print()
    _format_audit(result)
    console.print()


def _preview_table(columns: list[str], rows: list[dict[str, object]]) -> Table:
    table = Table(title="Preview", border_style="blue")
    for column in columns:
        table.add_column(column, overflow="fold")

    for row in rows:
        table.add_row(*(str(row.get(column, "")) for column in columns))

    return table


def _format_audit(result: QueryResult) -> None:
    console.print(Panel(result.intent, title="Interpreted Intent", border_style="cyan"))

    if result.resolved_columns:
        col_table = Table(title="Resolved Schema Entities", border_style="green")
        col_table.add_column("Column", style="bold")
        col_table.add_column("Matched From")
        col_table.add_column("Confidence", justify="right")
        for col in result.resolved_columns:
            conf = f"{col['confidence']:.0%}"
            col_table.add_row(str(col["column"]), str(col["matched_from"]), conf)
        console.print(col_table)

    plan_json = json.dumps(result.plan_dict, indent=2, default=str)
    console.print(
        Panel(
            Syntax(plan_json, "json", theme="monokai"),
            title="Generated Plan (IR)",
            border_style="yellow",
        )
    )
    console.print(
        Panel(
            Syntax(result.generated_code, "python", theme="monokai"),
            title="Generated Polars Code",
            border_style="magenta",
        )
    )
