"""Tests for schema profiling and semantic value inference."""

from __future__ import annotations

import datetime

import polars as pl

from polars_nlp.schema.metadata import SchemaInfo


def test_schema_profile_infers_roles() -> None:
    df = pl.DataFrame(
        {
            "account_name": ["Northwind", "Globex", "Initech"],
            "territory": ["West", "Central", "West"],
            "annual_revenue": [120000.0, 98000.0, 88000.0],
            "signed_at": [
                datetime.date(2024, 1, 5),
                datetime.date(2024, 2, 7),
                datetime.date(2024, 3, 9),
            ],
        }
    )
    schema = SchemaInfo.from_dataframe(df)

    assert schema.best_numeric_column(preferred_roles=("money",)).name == "annual_revenue"
    assert schema.best_temporal_column(preferred_roles=("event_time",)).name == "signed_at"
    assert "entity" in schema.get_column("account_name").roles


def test_match_value_to_column_prefers_semantic_column() -> None:
    df = pl.DataFrame(
        {
            "account_name": ["Northwind", "Globex", "Initech"],
            "territory": ["West", "Central", "West"],
            "stage": ["Active", "Pilot", "Pilot"],
        }
    )
    schema = SchemaInfo.from_dataframe(df)

    assert schema.match_value_to_column("west", preferred_roles=("location",)).name == "territory"
    assert schema.match_value_to_column("pilot", preferred_roles=("category",)).name == "stage"
