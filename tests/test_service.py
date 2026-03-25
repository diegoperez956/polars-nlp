"""Tests for the backend-friendly conversational service layer."""

from __future__ import annotations

import polars as pl

from polars_nlp.service.chat import DataChatSession


def test_session_answers_conversationally_for_semantic_filter() -> None:
    df = pl.DataFrame(
        {
            "account_name": ["Northwind", "Globex", "Initech"],
            "territory": ["West", "Central", "West"],
            "annual_revenue": [120000.0, 98000.0, 88000.0],
        }
    )
    session = DataChatSession.from_dataframe(df, source_name="accounts.csv")

    response = session.ask("average annual revenue for west")

    assert response.source_name == "accounts.csv"
    assert response.row_count == 1
    assert "average annual revenue" in response.message.lower()
    assert response.preview_rows[0]["annual_revenue"] == 104000.0


def test_session_supports_csv_loading_and_refinement(tmp_path: object) -> None:
    csv_path = tmp_path / "people.csv"
    df = pl.DataFrame(
        {
            "market": ["Seattle", "Seattle", "Austin"],
            "annual_revenue": [120000.0, 91000.0, 70000.0],
            "signed_at": ["2024-01-10", "2024-03-15", "2024-04-01"],
        }
    )
    df.write_csv(csv_path)

    session = DataChatSession.from_csv(str(csv_path))
    initial = session.ask("in Seattle")
    refined = session.ask("now over 100000")

    assert initial.row_count == 2
    assert refined.row_count == 1
    assert refined.preview_rows[0]["annual_revenue"] == 120000.0
