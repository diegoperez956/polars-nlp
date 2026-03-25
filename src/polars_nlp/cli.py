"""Typer CLI for polars-nlp: conversational query, REPL, and dashboard modes."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from polars_nlp.data.context import DatasetContext
from polars_nlp.demo.dataset import build_demo_dataframe
from polars_nlp.executor.formatter import format_chat_response
from polars_nlp.parser import ParseError
from polars_nlp.service.chat import DataChatSession
from polars_nlp.web.server import run_dashboard

app = typer.Typer(
    name="polars-nlp",
    help="Schema-aware conversational analytics without an LLM runtime.",
    no_args_is_help=True,
)
console = Console()

_HELP_TEXT = """\
[bold cyan]polars-nlp REPL Commands[/bold cyan]

[bold]Queries you can ask:[/bold]
  average age
  average revenue for west
  count by city
  people in New York and over 30
  top 5 highest salary
  rows after 2024-01-01
  most common region
  now only rows after 2024-01-01

[bold]REPL commands:[/bold]
  schema / columns               show column info and inferred roles
  show all / all                 show full dataset
  head / preview                 show first 10 rows
  undo / back                    revert to previous plan
  reset / clear                  clear session
  help / ?                       show this help
  quit / exit / q                exit REPL

[bold]Tip:[/bold]
  Use --verbose if you want the IR and generated Polars code.
"""


def _load_dataset(csv_path: Path | None) -> DatasetContext:
    if csv_path is None:
        return DatasetContext.from_dataframe(build_demo_dataframe(), source_name="demo dataset")
    return DatasetContext.from_csv(csv_path)


def _show_schema(session: DataChatSession) -> None:
    """Show schema information and inferred semantic roles."""
    table = Table(title="Schema", border_style="cyan")
    table.add_column("Column", style="bold")
    table.add_column("Type")
    table.add_column("Roles")
    table.add_column("Examples")

    for col in session.dataset.schema.columns:
        roles = ", ".join(col.roles) if col.roles else "-"
        examples = ", ".join(col.sample_values[:3]) if col.sample_values else "-"
        table.add_row(col.name, str(col.dtype), roles, examples)
    console.print(table)


def _handle_parse_error(error: Exception) -> None:
    if isinstance(error, ParseError):
        console.print(f"[red]Parse error:[/red] {error.detail}")
    else:
        console.print(f"[red]Error:[/red] {error}")


@app.command()
def query(
    text: str = typer.Argument(help="Natural language query to execute"),
    csv: Path | None = typer.Option(None, "--csv", help="CSV file to query"),
    verbose: bool = typer.Option(False, "--verbose", help="Show audit details and Polars code"),
) -> None:
    """Execute a single conversational query against a CSV or the bundled demo dataset."""
    session = DataChatSession(_load_dataset(csv))

    try:
        response = session.ask(text)
        format_chat_response(response, verbose=verbose)
    except Exception as error:
        _handle_parse_error(error)
        raise typer.Exit(1) from error


@app.command()
def repl(
    csv: Path | None = typer.Option(None, "--csv", help="CSV file to load"),
    verbose: bool = typer.Option(False, "--verbose", help="Show audit details and Polars code"),
) -> None:
    """Start an interactive conversational REPL session."""
    session = DataChatSession(_load_dataset(csv))
    df = session.dataset.df

    console.print("[bold cyan]polars-nlp REPL[/bold cyan]")
    console.print(
        f"Loaded {session.dataset.source_name}: {df.shape[0]} rows, {df.shape[1]} columns"
    )
    console.print(f"Columns: {', '.join(session.dataset.schema.column_names)}")
    console.print("Type [bold]help[/bold] for examples, [bold]quit[/bold] to leave.\n")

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

        if cmd in ("quit", "exit", "q"):
            console.print("Bye!")
            break
        if cmd in ("help", "?", "h"):
            console.print(_HELP_TEXT)
            continue
        if cmd in ("schema", "columns", "cols"):
            _show_schema(session)
            continue
        if cmd in ("show all", "all", "show everything", "show data", "data"):
            console.print(str(df))
            continue
        if cmd in ("head", "preview", "sample"):
            console.print(str(df.head(10)))
            continue
        if cmd in ("undo", "back", "go back"):
            if session.undo():
                console.print("[yellow]Reverted to previous query.[/yellow]")
            else:
                console.print("[yellow]Nothing to undo.[/yellow]")
            continue
        if cmd in ("reset", "clear", "remove filters", "clear filters"):
            session.reset()
            console.print("[yellow]Session reset.[/yellow]")
            continue

        try:
            response = session.ask(text)
            format_chat_response(response, verbose=verbose)
        except Exception as error:
            _handle_parse_error(error)


@app.command()
def dashboard(
    csv: Path | None = typer.Option(None, "--csv", help="CSV file to load"),
    host: str = typer.Option("127.0.0.1", "--host", help="Host to bind"),
    port: int = typer.Option(8000, "--port", help="Port to bind"),
) -> None:
    """Run a lightweight browser chat UI over a CSV or the demo dataset."""
    session = DataChatSession(_load_dataset(csv))
    console.print(f"[cyan]Serving dashboard for {session.dataset.source_name} at http://{host}:{port}[/cyan]")
    run_dashboard(session, host=host, port=port)


if __name__ == "__main__":
    app()
