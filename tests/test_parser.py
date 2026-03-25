"""Tests for the parser: normalize -> parse -> IR."""

from __future__ import annotations

import pytest

from polars_nlp.ir.nodes import AggFunc, FilterGroup, FilterOp, LogicalOp, SortDirection
from polars_nlp.parser import ParseError, parse_query
from polars_nlp.schema.metadata import SchemaInfo


class TestNormalization:
    def test_filler_stripping(self, schema: SchemaInfo) -> None:
        plan = parse_query("please show me the average age", schema)
        assert len(plan.aggregations) == 1
        assert plan.aggregations[0].func == AggFunc.MEAN

    def test_synonym_expansion(self, schema: SchemaInfo) -> None:
        plan = parse_query("avg age", schema)
        assert plan.aggregations[0].func == AggFunc.MEAN

    def test_std_synonym(self, schema: SchemaInfo) -> None:
        plan = parse_query("standard deviation of age", schema)
        assert plan.aggregations[0].func == AggFunc.STD


class TestAggregation:
    def test_average_age(self, schema: SchemaInfo) -> None:
        plan = parse_query("average age", schema)
        assert len(plan.aggregations) == 1
        assert plan.aggregations[0].func == AggFunc.MEAN
        assert plan.aggregations[0].column.name == "age"

    def test_sum_salary(self, schema: SchemaInfo) -> None:
        plan = parse_query("sum salary", schema)
        assert plan.aggregations[0].func == AggFunc.SUM
        assert plan.aggregations[0].column.name == "salary"


class TestGroupAggregation:
    def test_average_age_by_ethnicity(self, schema: SchemaInfo) -> None:
        plan = parse_query("average age by ethnicity", schema)
        assert plan.aggregations[0].func == AggFunc.MEAN
        assert plan.aggregations[0].column.name == "age"
        assert plan.group_by is not None
        assert plan.group_by.columns[0].name == "ethnicity"

    def test_count_by_ethnicity(self, schema: SchemaInfo) -> None:
        plan = parse_query("count by ethnicity", schema)
        assert plan.aggregations[0].func == AggFunc.COUNT
        assert plan.group_by is not None
        assert plan.group_by.columns[0].name == "ethnicity"


class TestTopN:
    def test_top_5_oldest(self, schema: SchemaInfo) -> None:
        plan = parse_query("top 5 oldest", schema)
        assert plan.limit is not None
        assert plan.limit.n == 5
        assert plan.sort is not None
        assert plan.sort.direction == SortDirection.DESC


class TestFilter:
    def test_rows_after_date(self, schema: SchemaInfo) -> None:
        plan = parse_query("rows after 2024-01-01", schema)
        assert len(plan.filters) == 1
        assert plan.filters[0].op == FilterOp.GT
        assert plan.filters[0].value.value == "2024-01-01"
        assert plan.filters[0].value.inferred_type == "date"

    def test_rows_where_equals(self, schema: SchemaInfo) -> None:
        plan = parse_query("rows where ethnicity equals Hispanic", schema)
        assert len(plan.filters) == 1
        assert plan.filters[0].column.name == "ethnicity"
        assert plan.filters[0].op == FilterOp.EQ
        assert plan.filters[0].value.value == "hispanic"  # normalizer lowercases


class TestCompoundFilters:
    def test_and_filter_ir(self, schema: SchemaInfo) -> None:
        plan = parse_query("rows where ethnicity equals Hispanic and age over 40", schema)
        assert len(plan.filters) == 2
        assert isinstance(plan.filter_expr, FilterGroup)
        assert plan.filter_expr.operator == LogicalOp.AND

    def test_or_filter_ir(self, schema: SchemaInfo) -> None:
        plan = parse_query("in New York or from Chicago", schema)
        assert len(plan.filters) == 2
        assert isinstance(plan.filter_expr, FilterGroup)
        assert plan.filter_expr.operator == LogicalOp.OR

    def test_and_has_higher_precedence_than_or(self, schema: SchemaInfo) -> None:
        plan = parse_query("in New York or from Chicago and over 40", schema)
        assert isinstance(plan.filter_expr, FilterGroup)
        assert plan.filter_expr.operator == LogicalOp.OR
        assert isinstance(plan.filter_expr.clauses[1], FilterGroup)
        assert plan.filter_expr.clauses[1].operator == LogicalOp.AND


class TestSort:
    def test_sort_by_age_descending(self, schema: SchemaInfo) -> None:
        plan = parse_query("sort by age descending", schema)
        assert plan.sort is not None
        assert plan.sort.column.name == "age"
        assert plan.sort.direction == SortDirection.DESC

    def test_sort_defaults_ascending(self, schema: SchemaInfo) -> None:
        plan = parse_query("sort by age", schema)
        assert plan.sort is not None
        assert plan.sort.direction == SortDirection.ASC


class TestUnique:
    def test_unique_last_names(self, schema: SchemaInfo) -> None:
        plan = parse_query("unique last names", schema)
        assert plan.unique is not None
        assert plan.unique.column.name == "last_name"


class TestRefinement:
    def test_now_prefix_marks_refinement(self, schema: SchemaInfo) -> None:
        plan = parse_query("now only rows after 2024-01-01", schema)
        assert plan.is_refinement is True
        assert len(plan.filters) == 1


class TestErrors:
    def test_empty_query(self, schema: SchemaInfo) -> None:
        with pytest.raises(ParseError):
            parse_query("", schema)

    def test_gibberish(self, schema: SchemaInfo) -> None:
        with pytest.raises(ParseError):
            parse_query("xyzzy plugh", schema)
