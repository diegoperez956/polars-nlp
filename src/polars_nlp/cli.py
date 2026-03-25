"""Typer CLI for polars-nlp: single-shot and REPL modes."""

from __future__ import annotations

import polars as pl
import typer
from rich.console import Console
from rich.table import Table

from polars_nlp.demo.dataset import build_demo_dataframe
from polars_nlp.executor.engine import QueryResult, execute
from polars_nlp.executor.formatter import format_result
from polars_nlp.ir.nodes import QueryPlan
from polars_nlp.parser import ParseError, parse_query
from polars_nlp.schema.metadata import SchemaInfo
from polars_nlp.schema.resolver import AmbiguousColumnError, UnresolvedColumnError

app = typer.Typer(
    name="polars-nlp",
    help="Terminal-first natural language compiler for Polars DataFrames.",
    no_args_is_help=True,
)
console = Console()

_HELP_TEXT = """\
[bold cyan]polars-nlp REPL Commands[/bold cyan]

[bold]Queries you can ask:[/bold]
  average age                    aggregate a column
  average age by ethnicity       aggregate with group-by
  count by city                  count per group
  count                          total row count
  top 5 oldest                   top N by superlative
  oldest                         single superlative
  bottom 3 by salary             bottom N
  first 10                       first N rows
  last 5                         last N rows
  sort by age descending         sort
  unique last names              unique values
  rows where city equals NYC     equality filter
  rows after 2000-01-01          date filter
  over 30                        comparison (infers column)
  salary above 90000             comparison with column
  age between 25 and 35          range filter
  in New York                    location filter
  not from Houston               negated location
  in New York and over 30        compound AND filters
  in New York or from Chicago    compound OR filters
  born after 1990                birth date filter
  median salary                  median aggregation
  salary spread                  min + max
  most common city               most frequent values
  average salary for Hispanic    filtered aggregation
  average salary for Hispanic in Houston over 30
                                 multi-clause filtered aggregation

[bold]Conversational phrasing:[/bold]
  what is the average salary?    question format
  how many people are there?     count phrasing
  who is the oldest?             superlative question
  show me everyone over 30       natural language
  people younger than 25         comparative filter

[bold]Session:[/bold]
  now sort by age                refine previous query
  now only rows after 2000-01-01 add filter to previous

[bold]REPL commands:[/bold]
  schema / columns               show column info
  show all / all                 show full dataset
  head / preview                 show first 10 rows
  undo / back                    revert to previous plan
  reset / clear                  clear session
  help / ?                       show this help
  quit / exit / q                exit REPL
"""


def _run_query(
    text: str,
    df: pl.DataFrame,
    schema: SchemaInfo,
    session_plan: QueryPlan | None = None,
) -> tuple[QueryResult, QueryPlan]:
    """Parse, compile, execute a query. Returns (result, current_plan)."""
    plan = parse_query(text, schema)

    if plan.is_refinement and session_plan is not None:
        plan = session_plan.merge(plan)

    result = execute(plan, df)
    return result, plan


def _show_schema(schema: SchemaInfo) -> None:
    """Show schema information as a rich table."""
    table = Table(title="Schema", border_style="cyan")
    table.add_column("Column", style="bold")
    table.add_column("Type")
    for col in schema.columns:
        table.add_row(col.name, str(col.dtype))
    console.print(table)


@app.command()
def query(
    text: str = typer.Argument(help="Natural language query to execute"),
) -> None:
    """Execute a single natural language query against the demo dataset."""
    df = build_demo_dataframe()
    schema = SchemaInfo.from_dataframe(df)

    try:
        result, _ = _run_query(text, df, schema)
        format_result(result)
    except ParseError as e:
        console.print(f"[red]Parse error:[/red] {e.detail}")
        raise typer.Exit(1)
    except (AmbiguousColumnError, UnresolvedColumnError) as e:
        console.print(f"[red]Column error:[/red] {e}")
        raise typer.Exit(1)


@app.command()
def repl() -> None:
    """Start an interactive REPL session with the demo dataset."""
    df = build_demo_dataframe()
    schema = SchemaInfo.from_dataframe(df)
    session_plan: QueryPlan | None = None
    prev_plan: QueryPlan | None = None  # for undo

    console.print("[bold cyan]polars-nlp REPL[/bold cyan]")
    console.print(f"Loaded demo dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    console.print(f"Columns: {', '.join(schema.column_names)}")
    console.print("Type [bold]help[/bold] for query examples, [bold]quit[/bold] to leave.\n")

    while True:
        try:
            text = console.input("[bold green]>>> [/bold green]")
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye!")
            break

        text = text.strip()
        if not text:
            continue

        cmd = text.lower()

        # Exit
        if cmd in ("quit", "exit", "q"):
            console.print("Bye!")
            break

        # Help
        if cmd in ("help", "?", "h"):
            console.print(_HELP_TEXT)
            continue

        # Schema info
        if cmd in ("schema", "columns", "cols"):
            _show_schema(schema)
            continue

        # Show all data
        if cmd in ("show all", "all", "show everything", "show data", "data"):
            console.print(str(df))
            continue

        # Preview (head)
        if cmd in ("head", "preview", "sample"):
            console.print(str(df.head(10)))
            continue

        # Undo
        if cmd in ("undo", "back", "go back"):
            if prev_plan is not None:
                session_plan = prev_plan
                prev_plan = None
                console.print("[yellow]Reverted to previous query.[/yellow]")
            else:
                console.print("[yellow]Nothing to undo.[/yellow]")
            continue

        # Reset
        if cmd in ("reset", "clear", "remove filters", "clear filters"):
            session_plan = None
            prev_plan = None
            console.print("[yellow]Session reset.[/yellow]")
            continue

        # Regular query
        try:
            prev_plan = session_plan  # save for undo
            result, session_plan = _run_query(text, df, schema, session_plan)
            format_result(result)
        except ParseError as e:
            console.print(f"[red]Parse error:[/red] {e.detail}")
        except (AmbiguousColumnError, UnresolvedColumnError) as e:
            console.print(f"[red]Column error:[/red] {e}")
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")


if __name__ == "__main__":
    app()
