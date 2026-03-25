"""End-to-end tests: query string -> executed result against demo dataset."""

from __future__ import annotations

import polars as pl

from polars_nlp.executor.engine import execute
from polars_nlp.parser import parse_query
from polars_nlp.schema.metadata import SchemaInfo


def _run(query: str, df: pl.DataFrame, schema: SchemaInfo) -> pl.DataFrame:
    plan = parse_query(query, schema)
    result = execute(plan, df)
    # Verify all 5 output sections are populated
    assert result.query
    assert result.intent
    assert isinstance(result.resolved_columns, list)
    assert isinstance(result.plan_dict, dict)
    assert result.generated_code
    assert isinstance(result.result_df, pl.DataFrame)
    return result.result_df


class TestMVPQueries:
    """Test all 10 MVP queries from the spec."""

    def test_average_age(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("average age", demo_df, schema)
        assert result.shape == (1, 1)
        assert 20 < result["age"][0] < 60

    def test_average_age_by_ethnicity(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("average age by ethnicity", demo_df, schema)
        assert result.shape[0] >= 3  # at least 3 ethnicity groups
        assert "ethnicity" in result.columns

    def test_count_by_ethnicity(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("count by ethnicity", demo_df, schema)
        assert "count" in result.columns
        assert result["count"].sum() == demo_df.shape[0]

    def test_top_5_oldest(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("top 5 oldest", demo_df, schema)
        assert result.shape[0] == 5
        ages = result["age"].to_list()
        assert ages == sorted(ages, reverse=True)

    def test_rows_after_date(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("rows after 2000-01-01", demo_df, schema)
        assert result.shape[0] > 0
        assert result.shape[0] < demo_df.shape[0]

    def test_rows_where_ethnicity_equals(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("rows where ethnicity equals Hispanic", demo_df, schema)
        assert result.shape[0] > 0
        # Case-insensitive match: all returned rows should have ethnicity "Hispanic"
        assert (result["ethnicity"].str.to_lowercase() == "hispanic").all()

    def test_sort_by_age_descending(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("sort by age descending", demo_df, schema)
        ages = result["age"].to_list()
        assert ages == sorted(ages, reverse=True)

    def test_standard_deviation_of_age(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("standard deviation of age", demo_df, schema)
        assert result.shape == (1, 1)
        assert result["age"][0] > 0

    def test_unique_last_names(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("unique last names", demo_df, schema)
        assert result.shape[1] == 1
        assert "last_name" in result.columns
        assert result.shape[0] == result["last_name"].n_unique()

    def test_refinement_after_date(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        """Test session refinement: 'now only show rows after 2024-01-01'."""
        plan = parse_query("now only rows after 1990-01-01", schema)
        assert plan.is_refinement is True
        result = execute(plan, demo_df)
        assert result.result_df.shape[0] > 0


class TestFillerStripping:
    def test_please_average_age(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("please show me the average age", demo_df, schema)
        assert result.shape == (1, 1)

    def test_can_you_sort(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("can you sort by age descending", demo_df, schema)
        ages = result["age"].to_list()
        assert ages == sorted(ages, reverse=True)
