"""Rich terminal formatting for query results."""

from __future__ import annotations

import json

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from polars_nlp.executor.engine import QueryResult

console = Console()


def format_result(result: QueryResult) -> None:
    """Pretty-print a QueryResult to the terminal using Rich."""
    console.print()

    # 1. Interpreted intent
    console.print(Panel(result.intent, title="Interpreted Intent", border_style="cyan"))

    # 2. Resolved schema entities
    if result.resolved_columns:
        col_table = Table(title="Resolved Schema Entities", border_style="green")
        col_table.add_column("Column", style="bold")
        col_table.add_column("Matched From")
        col_table.add_column("Confidence", justify="right")
        for col in result.resolved_columns:
            conf = f"{col['confidence']:.0%}"
            col_table.add_row(str(col["column"]), str(col["matched_from"]), conf)
        console.print(col_table)

    # 3. Generated plan / IR
    plan_json = json.dumps(result.plan_dict, indent=2, default=str)
    console.print(
        Panel(
            Syntax(plan_json, "json", theme="monokai"),
            title="Generated Plan (IR)",
            border_style="yellow",
        )
    )

    # 4. Generated Polars code
    console.print(
        Panel(
            Syntax(result.generated_code, "python", theme="monokai"),
            title="Generated Polars Code",
            border_style="magenta",
        )
    )

    # 5. Result preview
    result_str = str(result.result_df)
    console.print(Panel(result_str, title="Result Preview", border_style="blue"))
    console.print()
