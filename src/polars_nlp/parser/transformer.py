"""Lark Transformer: parse tree -> IR nodes."""

from __future__ import annotations

import datetime
from typing import Any

from lark import Token, Transformer

from polars_nlp.ir.nodes import (
    AggFunc,
    Aggregation,
    ColumnRef,
    Filter,
    FilterExpr,
    FilterOp,
    GroupBy,
    Limit,
    LiteralValue,
    LogicalOp,
    QueryPlan,
    Sort,
    SortDirection,
    Unique,
    collect_filter_leaves,
    combine_filter_exprs,
)
from polars_nlp.parser.normalizer import SUPERLATIVE_MAP
from polars_nlp.schema.metadata import SchemaInfo
from polars_nlp.schema.resolver import resolve_column

_AGG_MAP: dict[str, AggFunc] = {
    "average": AggFunc.MEAN,
    "sum": AggFunc.SUM,
    "count": AggFunc.COUNT,
    "min": AggFunc.MIN,
    "max": AggFunc.MAX,
    "std": AggFunc.STD,
    "median": AggFunc.MEDIAN,
}

_COMPARE_MAP: dict[str, FilterOp] = {
    "equals": FilterOp.EQ,
    "not_equals": FilterOp.NE,
    ">": FilterOp.GT,
    "<": FilterOp.LT,
    "gte": FilterOp.GE,
    "lte": FilterOp.LE,
}


class QueryTransformer(Transformer):  # type: ignore[type-arg]
    """Transform a Lark parse tree into IR nodes, resolving columns against schema."""

    def __init__(self, schema: SchemaInfo, source: str) -> None:
        super().__init__()
        self.schema = schema
        self.source = source
        self._is_refinement = False

    def _resolve(self, text: str) -> ColumnRef:
        return resolve_column(text, self.schema)

    def _from_meta(self, name: str, original_text: str, confidence: float) -> ColumnRef:
        return ColumnRef(name=name, original_text=original_text, confidence=confidence)

    # ── Terminals ────────────────────────────────────────────────────

    def COL_WORD(self, token: Token) -> str:
        return str(token)

    def NUMBER(self, token: Token) -> int:
        return int(token)

    def DATE(self, token: Token) -> datetime.date:
        return datetime.date.fromisoformat(str(token))

    def AGG_FUNC(self, token: Token) -> AggFunc:
        return _AGG_MAP[str(token)]

    def COMPARE_OP(self, token: Token) -> FilterOp:
        return _COMPARE_MAP[str(token)]

    def COMP_OP(self, token: Token) -> str:
        return str(token)

    def DIRECTION(self, token: Token) -> SortDirection:
        return SortDirection.ASC if str(token) == "ascending" else SortDirection.DESC

    def SUPERLATIVE(self, token: Token) -> str:
        return str(token)

    # ── Basic rules ──────────────────────────────────────────────────

    def col_ref(self, items: list[str]) -> str:
        return " ".join(items)

    def value(self, items: list[Any]) -> LiteralValue:
        if len(items) == 1:
            v = items[0]
            if isinstance(v, datetime.date):
                return LiteralValue(value=v.isoformat(), inferred_type="date")
            if isinstance(v, int):
                return LiteralValue(value=v, inferred_type="int")
        raw = " ".join(str(x) for x in items)
        return LiteralValue(value=raw, inferred_type="string")

    def refinement(self, _items: list[Any]) -> None:
        self._is_refinement = True

    def filter_atom(self, items: list[FilterExpr]) -> FilterExpr:
        return items[0]

    def agg_filter_atom(self, items: list[FilterExpr]) -> FilterExpr:
        return items[0]

    def filter_term(self, items: list[FilterExpr]) -> FilterExpr:
        expr = combine_filter_exprs(LogicalOp.AND, *items)
        if expr is None:
            raise ValueError("Expected at least one filter term")
        return expr

    def filter_expr(self, items: list[FilterExpr]) -> FilterExpr:
        expr = combine_filter_exprs(LogicalOp.OR, *items)
        if expr is None:
            raise ValueError("Expected at least one filter expression")
        return expr

    def _plan_with_filter_expr(self, expr: FilterExpr) -> QueryPlan:
        return QueryPlan(
            source=self.source,
            filters=collect_filter_leaves(expr),
            filter_expr=expr,
        )

    # ── Aggregation rules ────────────────────────────────────────────

    def agg_query(self, items: list[Any]) -> QueryPlan:
        func, col_text = items[0], items[1]
        col = self._resolve(col_text)
        return QueryPlan(
            source=self.source,
            aggregations=(Aggregation(func=func, column=col),),
        )

    def group_agg_query(self, items: list[Any]) -> QueryPlan:
        func, agg_col_text, group_col_text = items[0], items[1], items[2]
        agg_col = self._resolve(agg_col_text)
        group_col = self._resolve(group_col_text)
        return QueryPlan(
            source=self.source,
            aggregations=(Aggregation(func=func, column=agg_col),),
            group_by=GroupBy(columns=(group_col,)),
        )

    def count_by_query(self, items: list[Any]) -> QueryPlan:
        group_col = self._resolve(items[0])
        return QueryPlan(
            source=self.source,
            aggregations=(Aggregation(func=AggFunc.COUNT, column=group_col),),
            group_by=GroupBy(columns=(group_col,)),
        )

    def count_all_query(self, _items: list[Any]) -> QueryPlan:
        # Standalone "count" → total row count
        col = ColumnRef(name="*", original_text="(all rows)", confidence=1.0)
        return QueryPlan(
            source=self.source,
            aggregations=(Aggregation(func=AggFunc.COUNT, column=col),),
        )

    def most_common_query(self, items: list[Any]) -> QueryPlan:
        """'most common city' or 'top 5 most common cities' → count by col, sort desc."""
        n = None
        col_text = None
        for item in items:
            if isinstance(item, int):
                n = item
            elif isinstance(item, str):
                col_text = item

        col = self._resolve(col_text) if col_text else self._first_string_col()
        limit = Limit(n=n) if n else None
        return QueryPlan(
            source=self.source,
            aggregations=(Aggregation(func=AggFunc.COUNT, column=col),),
            group_by=GroupBy(columns=(col,)),
            sort=Sort(column=ColumnRef("count", "(count)", 1.0), direction=SortDirection.DESC),
            limit=limit,
        )

    def _first_string_col(self) -> ColumnRef:
        match = self.schema.best_string_column(
            preferred_roles=("category", "location"),
            exclude_roles=("person_name",),
        )
        if match is not None:
            return self._from_meta(match.name, "(inferred)", 0.78)

        first = self.schema.column_names[0]
        return ColumnRef(name=first, original_text="(inferred)", confidence=0.5)

    def spread_query(self, items: list[Any]) -> QueryPlan:
        """'salary spread' or 'spread of age' → min + max."""
        col_text = items[0]
        col = self._resolve(col_text)
        return QueryPlan(
            source=self.source,
            aggregations=(
                Aggregation(func=AggFunc.MIN, column=col),
                Aggregation(func=AggFunc.MAX, column=col),
            ),
        )

    def filtered_agg_query(self, items: list[Any]) -> QueryPlan:
        """'average salary for hispanic' → filter + aggregate."""
        func, col_text, filter_expr = items[0], items[1], items[2]
        col = self._resolve(col_text)
        return QueryPlan(
            source=self.source,
            aggregations=(Aggregation(func=func, column=col),),
            filters=collect_filter_leaves(filter_expr),
            filter_expr=filter_expr,
        )

    def _infer_string_column(self, value: str) -> ColumnRef:
        """Infer which string column a value likely belongs to."""
        match = self.schema.match_value_to_column(value)
        if match is not None:
            return self._from_meta(match.name, value, 0.9)

        fallback = self.schema.best_string_column(
            preferred_roles=("category",),
            exclude_roles=("person_name",),
        )
        if fallback is not None:
            return self._from_meta(fallback.name, value, 0.68)

        raise ValueError(f"No string column found to match value '{value}'")

    # ── Top / Bottom / Head / Tail ───────────────────────────────────

    def top_n_query(self, items: list[Any]) -> QueryPlan:
        n = items[0]
        superlative = None
        col_text = None

        for item in items[1:]:
            if isinstance(item, str) and item in SUPERLATIVE_MAP:
                superlative = item
            elif isinstance(item, str):
                col_text = item

        if superlative:
            direction = (
                SortDirection.DESC if SUPERLATIVE_MAP[superlative] == "desc" else SortDirection.ASC
            )
            if col_text:
                sort_col = self._resolve(col_text)
            else:
                sort_col = self._infer_sort_column(superlative)
        else:
            direction = SortDirection.DESC
            sort_col = self._resolve(col_text) if col_text else self._first_numeric_col()

        return QueryPlan(
            source=self.source,
            sort=Sort(column=sort_col, direction=direction),
            limit=Limit(n=n),
        )

    def superlative_query(self, items: list[Any]) -> QueryPlan:
        """'oldest', 'youngest 3', 'oldest people' → sort + limit."""
        superlative = items[0]
        n = 1  # default to 1 if no number given
        col_text = None

        for item in items[1:]:
            if isinstance(item, int):
                n = item
            elif isinstance(item, str):
                col_text = item

        direction = (
            SortDirection.DESC if SUPERLATIVE_MAP.get(superlative) == "desc" else SortDirection.ASC
        )

        if col_text:
            sort_col = self._resolve(col_text)
        else:
            sort_col = self._infer_sort_column(superlative)

        return QueryPlan(
            source=self.source,
            sort=Sort(column=sort_col, direction=direction),
            limit=Limit(n=n),
        )

    def bottom_n_query(self, items: list[Any]) -> QueryPlan:
        """'bottom 5 by salary' → sort asc + limit."""
        n = items[0]
        col_text = items[1] if len(items) > 1 else None
        if col_text:
            sort_col = self._resolve(col_text)
        else:
            sort_col = self._first_numeric_col()

        return QueryPlan(
            source=self.source,
            sort=Sort(column=sort_col, direction=SortDirection.ASC),
            limit=Limit(n=n),
        )

    def head_query(self, items: list[Any]) -> QueryPlan:
        """'first 10' → head(10)."""
        n = items[0]
        return QueryPlan(source=self.source, limit=Limit(n=n))

    def tail_query(self, items: list[Any]) -> QueryPlan:
        """'last 5' → sort desc + limit (approximation without tail)."""
        n = items[0]
        # Use negative sort order on first column as proxy for "last N rows"
        # In practice, just limit from the end
        return QueryPlan(
            source=self.source,
            limit=Limit(n=-n),  # negative signals "from end" to compiler
        )

    # ── Filter rules ─────────────────────────────────────────────────

    def filter_after(self, items: list[Any]) -> Filter:
        val = self._coerce_date_value(items[0])
        date_col = self._resolve_date_col()
        return Filter(column=date_col, op=FilterOp.GT, value=val)

    def filter_before(self, items: list[Any]) -> Filter:
        val = self._coerce_date_value(items[0])
        date_col = self._resolve_date_col()
        return Filter(column=date_col, op=FilterOp.LT, value=val)

    def filter_compare(self, items: list[Any]) -> Filter:
        col_text, op, val = items[0], items[1], items[2]
        col = self._resolve(col_text)
        return Filter(column=col, op=op, value=val)

    def between_filter(self, items: list[Any]) -> FilterExpr:
        """'age between 25 and 35' or 'between 25 and 35'."""
        if len(items) == 3:
            col_text, low, high = items[0], items[1], items[2]
            col = self._resolve(col_text)
        else:
            low, high = items[0], items[1]
            col = self._first_numeric_col()

        expr = combine_filter_exprs(
            LogicalOp.AND,
            Filter(column=col, op=FilterOp.GE, value=low),
            Filter(column=col, op=FilterOp.LE, value=high),
        )
        if expr is None:
            raise ValueError("Could not build between filter")
        return expr

    def comparison_filter(self, items: list[Any]) -> Filter:
        """'over 30', 'salary over 80000', 'age under 25'."""
        if len(items) == 3:
            col_text, comp_op, val = items[0], items[1], items[2]
            col = self._resolve(col_text)
        else:
            comp_op, val = items[0], items[1]
            col = self._infer_column_from_value(val)

        op = FilterOp.GT if comp_op == "over" else FilterOp.LT
        return Filter(column=col, op=op, value=val)

    def location_filter(self, items: list[Any]) -> Filter:
        """'in New York', 'from Houston'."""
        val = items[0]
        matched = self.schema.match_value_to_column(str(val.value), preferred_roles=("location",))
        col = (
            self._from_meta(matched.name, str(val.value), 0.92)
            if matched is not None
            else self._infer_location_column()
        )
        return Filter(column=col, op=FilterOp.EQ, value=val)

    def negation_location_filter(self, items: list[Any]) -> Filter:
        """'not_from New York', 'not_in Houston'."""
        val = items[0]
        matched = self.schema.match_value_to_column(str(val.value), preferred_roles=("location",))
        col = (
            self._from_meta(matched.name, str(val.value), 0.92)
            if matched is not None
            else self._infer_location_column()
        )
        return Filter(column=col, op=FilterOp.NE, value=val)

    def born_after_filter(self, items: list[Any]) -> Filter:
        val = self._coerce_date_value(items[0])
        date_col = self._resolve_date_col()
        return Filter(column=date_col, op=FilterOp.GT, value=val)

    def born_before_filter(self, items: list[Any]) -> Filter:
        val = self._coerce_date_value(items[0])
        date_col = self._resolve_date_col()
        return Filter(column=date_col, op=FilterOp.LT, value=val)

    def inferred_value_filter(self, items: list[Any]) -> Filter:
        val = items[0]
        filter_col = self._infer_string_column(str(val.value))
        return Filter(column=filter_col, op=FilterOp.EQ, value=val)

    # ── Sort / Unique / Select ───────────────────────────────────────

    def sort_query(self, items: list[Any]) -> QueryPlan:
        col_text = items[0]
        direction = items[1] if len(items) > 1 else SortDirection.ASC
        col = self._resolve(col_text)
        return QueryPlan(
            source=self.source,
            sort=Sort(column=col, direction=direction),
        )

    def unique_query(self, items: list[Any]) -> QueryPlan:
        col = self._resolve(items[0])
        return QueryPlan(
            source=self.source,
            unique=Unique(column=col),
        )

    def select_query(self, items: list[Any]) -> QueryPlan:
        self._resolve(items[0])  # validate column exists
        return QueryPlan(source=self.source)

    def filter_query(self, items: list[Any]) -> QueryPlan:
        return self._plan_with_filter_expr(items[0])

    def operation(self, items: list[Any]) -> QueryPlan:
        return items[0]

    def start(self, items: list[Any]) -> QueryPlan:
        plan = None
        for item in items:
            if isinstance(item, QueryPlan):
                plan = item

        if plan is None:
            raise ValueError(f"Could not parse query: {self.source}")

        if self._is_refinement:
            plan = QueryPlan(
                source=plan.source,
                aggregations=plan.aggregations,
                filters=plan.filters,
                filter_expr=plan.filter_expr,
                group_by=plan.group_by,
                sort=plan.sort,
                limit=plan.limit,
                unique=plan.unique,
                is_refinement=True,
            )
        return plan

    # ── Inference helpers ────────────────────────────────────────────

    def _infer_sort_column(self, superlative: str) -> ColumnRef:
        age_hints = {"oldest", "youngest"}
        if superlative in age_hints:
            age_col = self.schema.best_numeric_column(preferred_roles=("age",))
            if age_col is not None:
                return self._from_meta(age_col.name, superlative, 0.92)
            date_col = self.schema.best_temporal_column(preferred_roles=("birth_date",))
            if date_col is not None:
                return self._from_meta(date_col.name, superlative, 0.82)

        wealth_hints = {"richest", "poorest"}
        if superlative in wealth_hints:
            money_col = self.schema.best_numeric_column(preferred_roles=("money",))
            if money_col is not None:
                return self._from_meta(money_col.name, superlative, 0.92)

        return self._first_numeric_col()

    def _first_numeric_col(self) -> ColumnRef:
        numeric = self.schema.best_numeric_column(preferred_roles=("measure",))
        if numeric is not None:
            return self._from_meta(numeric.name, "(inferred)", 0.76)
        name = self.schema.column_names[0]
        return ColumnRef(name=name, original_text="(inferred)", confidence=0.5)

    def _resolve_date_col(self) -> ColumnRef:
        date_col = self.schema.best_temporal_column(preferred_roles=("event_time", "birth_date"))
        if date_col is not None:
            return self._from_meta(date_col.name, "(date column)", 0.9)
        for name in self.schema.column_names:
            if "date" in name.lower():
                return ColumnRef(name=name, original_text="(date column)", confidence=0.8)
        raise ValueError("No date column found in schema for temporal filter")

    def _infer_column_from_value(self, val: LiteralValue) -> ColumnRef:
        """Infer column from value type: numeric → first numeric col, date → first date col."""
        if val.inferred_type in ("int", "float"):
            age_col = self.schema.best_numeric_column(preferred_roles=("age",))
            if age_col is not None:
                return self._from_meta(age_col.name, "(inferred)", 0.84)
            return self._first_numeric_col()
        if val.inferred_type == "date":
            return self._resolve_date_col()
        matched = self.schema.match_value_to_column(str(val.value))
        if matched is not None:
            return self._from_meta(matched.name, str(val.value), 0.88)
        return self._infer_location_column()

    def _infer_location_column(self) -> ColumnRef:
        """Infer a location/category string column (prefer 'city', 'state', etc.)."""
        location_col = self.schema.best_string_column(
            preferred_roles=("location",),
            exclude_roles=("person_name",),
        )
        if location_col is not None:
            return self._from_meta(location_col.name, "(location)", 0.9)

        fallback = self.schema.best_string_column(
            preferred_roles=("category",),
            exclude_roles=("person_name",),
        )
        if fallback is not None:
            return self._from_meta(fallback.name, "(inferred)", 0.68)

        raise ValueError("No string column found for location filter")

    def _coerce_date_value(self, val: LiteralValue) -> LiteralValue:
        """Convert year-only integers to date values (e.g., 1995 → 1995-01-01)."""
        if val.inferred_type == "int" and 1900 <= val.value <= 2100:
            date_str = f"{val.value}-01-01"
            return LiteralValue(value=date_str, inferred_type="date")
        return val
