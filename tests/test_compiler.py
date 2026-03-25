"""Tests for the Polars compiler and code printer."""

from __future__ import annotations

import polars as pl
import pytest

from polars_nlp.compiler.code_printer import plan_to_code
from polars_nlp.compiler.polars_compiler import compile_plan
from polars_nlp.ir.nodes import (
    AggFunc,
    Aggregation,
    ColumnRef,
    Filter,
    FilterGroup,
    FilterOp,
    GroupBy,
    Limit,
    LiteralValue,
    LogicalOp,
    QueryPlan,
    Sort,
    SortDirection,
    Unique,
)


@pytest.fixture
def simple_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "name": ["Alice", "Bob", "Charlie", "Diana"],
            "age": [25, 35, 30, 28],
            "city": ["NYC", "NYC", "LA", "LA"],
        }
    )


class TestCompiler:
    def test_simple_aggregation(self, simple_df: pl.DataFrame) -> None:
        plan = QueryPlan(
            source="average age",
            aggregations=(Aggregation(AggFunc.MEAN, ColumnRef("age", "age")),),
        )
        result = compile_plan(plan, simple_df).collect()
        assert result.shape == (1, 1)
        assert result["age"][0] == pytest.approx(29.5)

    def test_group_by_aggregation(self, simple_df: pl.DataFrame) -> None:
        plan = QueryPlan(
            source="average age by city",
            aggregations=(Aggregation(AggFunc.MEAN, ColumnRef("age", "age")),),
            group_by=GroupBy(columns=(ColumnRef("city", "city"),)),
        )
        result = compile_plan(plan, simple_df).collect()
        assert result.shape[0] == 2  # NYC and LA

    def test_filter_eq(self, simple_df: pl.DataFrame) -> None:
        plan = QueryPlan(
            source="rows where city equals NYC",
            filters=(
                Filter(
                    ColumnRef("city", "city"),
                    FilterOp.EQ,
                    LiteralValue("NYC", "string"),
                ),
            ),
        )
        result = compile_plan(plan, simple_df).collect()
        assert result.shape[0] == 2

    def test_filter_or_group(self, simple_df: pl.DataFrame) -> None:
        city_filter = Filter(
            ColumnRef("city", "city"),
            FilterOp.EQ,
            LiteralValue("NYC", "string"),
        )
        age_filter = Filter(
            ColumnRef("age", "age"),
            FilterOp.GT,
            LiteralValue(29, "int"),
        )
        plan = QueryPlan(
            source="city equals NYC or age over 29",
            filters=(city_filter, age_filter),
            filter_expr=FilterGroup(LogicalOp.OR, (city_filter, age_filter)),
        )
        result = compile_plan(plan, simple_df).collect()
        assert set(result["name"].to_list()) == {"Alice", "Bob", "Charlie"}

    def test_sort_descending(self, simple_df: pl.DataFrame) -> None:
        plan = QueryPlan(
            source="sort by age descending",
            sort=Sort(ColumnRef("age", "age"), SortDirection.DESC),
        )
        result = compile_plan(plan, simple_df).collect()
        assert result["age"][0] == 35

    def test_limit(self, simple_df: pl.DataFrame) -> None:
        plan = QueryPlan(
            source="top 2",
            sort=Sort(ColumnRef("age", "age"), SortDirection.DESC),
            limit=Limit(2),
        )
        result = compile_plan(plan, simple_df).collect()
        assert result.shape[0] == 2

    def test_unique(self, simple_df: pl.DataFrame) -> None:
        plan = QueryPlan(
            source="unique city",
            unique=Unique(ColumnRef("city", "city")),
        )
        result = compile_plan(plan, simple_df).collect()
        assert result.shape[0] == 2

    def test_count(self, simple_df: pl.DataFrame) -> None:
        plan = QueryPlan(
            source="count by city",
            aggregations=(Aggregation(AggFunc.COUNT, ColumnRef("city", "city")),),
            group_by=GroupBy(columns=(ColumnRef("city", "city"),)),
        )
        result = compile_plan(plan, simple_df).collect()
        assert result.shape[0] == 2
        assert "count" in result.columns


class TestCodePrinter:
    def test_simple_agg_code(self) -> None:
        plan = QueryPlan(
            source="average age",
            aggregations=(Aggregation(AggFunc.MEAN, ColumnRef("age", "age")),),
        )
        code = plan_to_code(plan)
        assert 'pl.col("age").mean()' in code

    def test_filter_code(self) -> None:
        plan = QueryPlan(
            source="filter",
            filters=(
                Filter(
                    ColumnRef("city", "city"),
                    FilterOp.EQ,
                    LiteralValue("NYC", "string"),
                ),
            ),
        )
        code = plan_to_code(plan)
        assert 'pl.col("city") == "NYC"' in code

    def test_or_filter_code(self) -> None:
        city_filter = Filter(
            ColumnRef("city", "city"),
            FilterOp.EQ,
            LiteralValue("NYC", "string"),
        )
        age_filter = Filter(
            ColumnRef("age", "age"),
            FilterOp.GT,
            LiteralValue(29, "int"),
        )
        plan = QueryPlan(
            source="filter",
            filters=(city_filter, age_filter),
            filter_expr=FilterGroup(LogicalOp.OR, (city_filter, age_filter)),
        )
        code = plan_to_code(plan)
        assert ".filter(" in code
        assert " | " in code

    def test_sort_code(self) -> None:
        plan = QueryPlan(
            source="sort",
            sort=Sort(ColumnRef("age", "age"), SortDirection.DESC),
        )
        code = plan_to_code(plan)
        assert 'sort("age", descending=True)' in code
