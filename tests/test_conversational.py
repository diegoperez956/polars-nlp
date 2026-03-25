"""Tests for conversational query patterns — the expanded grammar."""

from __future__ import annotations

import polars as pl

from polars_nlp.executor.engine import execute
from polars_nlp.ir.nodes import AggFunc, FilterOp, SortDirection
from polars_nlp.parser import parse_query
from polars_nlp.schema.metadata import SchemaInfo


def _run(query: str, df: pl.DataFrame, schema: SchemaInfo) -> pl.DataFrame:
    plan = parse_query(query, schema)
    result = execute(plan, df)
    assert isinstance(result.result_df, pl.DataFrame)
    return result.result_df


class TestConversationalPhrasing:
    """Natural language phrasing that should parse correctly."""

    def test_who_is_the_oldest(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("who is the oldest?", demo_df, schema)
        assert result.shape[0] == 1

    def test_whats_the_average(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("what's the average salary?", demo_df, schema)
        assert result.shape == (1, 1)

    def test_how_many(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("how many people are there?", demo_df, schema)
        assert result["count"][0] == 50

    def test_how_many_by(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("how many people in each city?", demo_df, schema)
        assert "count" in result.columns

    def test_who_earns_the_most(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("who earns the most?", demo_df, schema)
        assert result.shape[0] == 1

    def test_what_is_max_age(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("what is the max age?", demo_df, schema)
        assert result.shape == (1, 1)

    def test_what_cities(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("what cities do we have?", demo_df, schema)
        assert result.shape[0] > 0


class TestComparisonFilters:
    """'over', 'under', 'above', 'below', 'greater than', 'less than'."""

    def test_over_30(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("show me everyone over 30", demo_df, schema)
        assert all(result["age"] > 30)

    def test_salary_above(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("salary above 90000", demo_df, schema)
        assert all(result["salary"] > 90000)

    def test_age_less_than(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("age less than 25", demo_df, schema)
        assert all(result["age"] < 25)

    def test_older_than(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("people older than 40", demo_df, schema)
        assert all(result["age"] > 40)

    def test_salary_greater_than(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("salary greater than 80000", demo_df, schema)
        assert all(result["salary"] > 80000)


class TestRangeFilters:
    """'between X and Y' pattern."""

    def test_between(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("people between 25 and 35", demo_df, schema)
        ages = result["age"].to_list()
        assert all(25 <= a <= 35 for a in ages)

    def test_age_between(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("age between 20 and 30", demo_df, schema)
        ages = result["age"].to_list()
        assert all(20 <= a <= 30 for a in ages)


class TestLocationFilters:
    """'in <city>', 'from <city>', 'not from <city>'."""

    def test_in_city(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("people in New York", demo_df, schema)
        assert result.shape[0] >= 1

    def test_from_city(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("everyone from Houston", demo_df, schema)
        assert result.shape[0] >= 1

    def test_not_from(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("people not from New York", demo_df, schema)
        assert result.shape[0] > 0
        assert result.shape[0] < demo_df.shape[0]


class TestCompoundFilters:
    """Compound filter clauses with AND / OR precedence."""

    def test_location_and_age(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("people in New York and over 20", demo_df, schema)
        assert result.shape[0] == 1
        assert result["city"].to_list() == ["New York"]
        assert all(result["age"] > 20)

    def test_location_or_location(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("people in New York or from Chicago", demo_df, schema)
        assert result.shape[0] == 2
        assert set(result["city"].to_list()) == {"New York", "Chicago"}

    def test_filtered_agg_with_multiple_clauses(
        self,
        demo_df: pl.DataFrame,
        schema: SchemaInfo,
    ) -> None:
        result = _run("average salary for Hispanic in Houston over 30", demo_df, schema)
        assert result.shape == (1, 1)
        assert result["salary"][0] == 68000.0

    def test_and_precedence_over_or(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("people in New York or from Chicago and over 40", demo_df, schema)
        assert set(result["first_name"].to_list()) == {"Alice", "Bob"}


class TestSuperlatives:
    """Superlative-first patterns: 'oldest', 'youngest 3'."""

    def test_youngest(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("youngest person", demo_df, schema)
        assert result.shape[0] == 1

    def test_oldest_3(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("oldest 3 people", demo_df, schema)
        assert result.shape[0] == 3
        ages = result["age"].to_list()
        assert ages == sorted(ages, reverse=True)

    def test_richest(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("richest person", demo_df, schema)
        assert result.shape[0] == 1


class TestBottomHeadTail:
    """'bottom N', 'first N', 'last N'."""

    def test_bottom_5(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("bottom 5 by salary", demo_df, schema)
        assert result.shape[0] == 5
        salaries = result["salary"].to_list()
        assert salaries == sorted(salaries)

    def test_first_10(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("first 10 rows", demo_df, schema)
        assert result.shape[0] == 10

    def test_last_5(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("last 5 rows", demo_df, schema)
        assert result.shape[0] == 5


class TestNewAggregations:
    """Median, standalone count, spread, most common, filtered agg."""

    def test_median(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("median age", demo_df, schema)
        assert result.shape == (1, 1)

    def test_standalone_count(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("count", demo_df, schema)
        assert result["count"][0] == 50

    def test_spread(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("salary spread", demo_df, schema)
        assert result.shape == (1, 2)

    def test_salary_range(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("salary range", demo_df, schema)
        assert result.shape == (1, 2)

    def test_most_common(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("most common city", demo_df, schema)
        assert "count" in result.columns
        # Should be sorted by count descending
        counts = result["count"].to_list()
        assert counts == sorted(counts, reverse=True)

    def test_top_5_most_common(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("what are top 5 most recurring cities", demo_df, schema)
        assert result.shape[0] == 5

    def test_mode_city(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("mode city", demo_df, schema)
        assert "count" in result.columns

    def test_filtered_agg(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("average salary for Hispanic people", demo_df, schema)
        assert result.shape == (1, 1)


class TestBornFilter:
    """'born after/before YEAR'."""

    def test_born_after(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("born after 1995", demo_df, schema)
        assert result.shape[0] > 0

    def test_born_before(self, demo_df: pl.DataFrame, schema: SchemaInfo) -> None:
        result = _run("born before 1980", demo_df, schema)
        assert result.shape[0] > 0


class TestParserIR:
    """Verify IR structure for new patterns."""

    def test_comparison_filter_ir(self, schema: SchemaInfo) -> None:
        plan = parse_query("over 30", schema)
        assert len(plan.filters) == 1
        assert plan.filters[0].op == FilterOp.GT

    def test_between_ir(self, schema: SchemaInfo) -> None:
        plan = parse_query("age between 20 and 40", schema)
        assert len(plan.filters) == 2
        assert plan.filters[0].op == FilterOp.GE
        assert plan.filters[1].op == FilterOp.LE

    def test_superlative_ir(self, schema: SchemaInfo) -> None:
        plan = parse_query("oldest", schema)
        assert plan.sort is not None
        assert plan.sort.direction == SortDirection.DESC
        assert plan.limit is not None
        assert plan.limit.n == 1

    def test_born_after_year_coerced_to_date(self, schema: SchemaInfo) -> None:
        plan = parse_query("born after 1990", schema)
        assert plan.filters[0].value.inferred_type == "date"
        assert plan.filters[0].value.value == "1990-01-01"

    def test_count_all_ir(self, schema: SchemaInfo) -> None:
        plan = parse_query("count", schema)
        assert len(plan.aggregations) == 1
        assert plan.aggregations[0].func == AggFunc.COUNT

    def test_refinement_merges_with_boolean_filters(
        self,
        demo_df: pl.DataFrame,
        schema: SchemaInfo,
    ) -> None:
        base_plan = parse_query("people in New York or from Chicago", schema)
        refinement = parse_query("now over 40", schema)
        merged = base_plan.merge(refinement)
        result = execute(merged, demo_df)
        assert result.result_df["first_name"].to_list() == ["Bob"]
