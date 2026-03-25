"""Compile IR QueryPlan to Polars LazyFrame operations."""

from __future__ import annotations

import datetime

import polars as pl

from polars_nlp.ir.nodes import (
    AggFunc,
    Filter,
    FilterExpr,
    FilterOp,
    LogicalOp,
    QueryPlan,
    SortDirection,
)

_AGG_FUNC_MAP = {
    AggFunc.MEAN: "mean",
    AggFunc.SUM: "sum",
    AggFunc.COUNT: "len",
    AggFunc.MIN: "min",
    AggFunc.MAX: "max",
    AggFunc.STD: "std",
    AggFunc.MEDIAN: "median",
}


def _compile_filter(f: Filter) -> pl.Expr:
    """Compile a single Filter IR node to a Polars expression."""
    col = pl.col(f.column.name)

    # Parse the value to its proper type
    val = f.value.value
    if f.value.inferred_type == "date":
        val = datetime.date.fromisoformat(str(val))
    elif f.value.inferred_type == "int":
        val = int(val)
    elif f.value.inferred_type == "float":
        val = float(val)

    # Case-insensitive string comparison
    if f.value.inferred_type == "string" and f.op in (FilterOp.EQ, FilterOp.NE):
        lower_col = col.str.to_lowercase()
        lower_val = pl.lit(str(val).lower())
        if f.op == FilterOp.EQ:
            return lower_col.eq(lower_val)
        return lower_col.ne(lower_val)

    lit = pl.lit(val)

    op_map = {
        FilterOp.EQ: col.eq(lit),
        FilterOp.NE: col.ne(lit),
        FilterOp.GT: col.__gt__(lit),
        FilterOp.GE: col.__ge__(lit),
        FilterOp.LT: col.__lt__(lit),
        FilterOp.LE: col.__le__(lit),
    }
    return op_map[f.op]


def _compile_filter_expr(expr: FilterExpr) -> pl.Expr:
    """Compile a boolean filter expression into a single Polars predicate."""
    if isinstance(expr, Filter):
        return _compile_filter(expr)

    compiled = [_compile_filter_expr(clause) for clause in expr.clauses]
    predicate = compiled[0]
    for clause in compiled[1:]:
        if expr.operator == LogicalOp.AND:
            predicate = predicate & clause
        else:
            predicate = predicate | clause
    return predicate


def compile_plan(plan: QueryPlan, df: pl.DataFrame) -> pl.LazyFrame:
    """Compile a QueryPlan into a Polars LazyFrame chain."""
    lf = df.lazy()

    # 1. Apply filters
    if plan.filter_expr is not None:
        lf = lf.filter(_compile_filter_expr(plan.filter_expr))
    else:
        for f in plan.filters:
            lf = lf.filter(_compile_filter(f))

    # 2. Group-by + aggregations
    if plan.group_by and plan.aggregations:
        group_cols = [c.name for c in plan.group_by.columns]
        agg_exprs: list[pl.Expr] = []
        for agg in plan.aggregations:
            if agg.func == AggFunc.COUNT:
                agg_exprs.append(pl.len().alias("count"))
            else:
                method = _AGG_FUNC_MAP[agg.func]
                agg_exprs.append(getattr(pl.col(agg.column.name), method)())
        lf = lf.group_by(group_cols).agg(agg_exprs)

    # 3. Standalone aggregations (no group-by)
    elif plan.aggregations and not plan.group_by:
        select_exprs: list[pl.Expr] = []
        for agg in plan.aggregations:
            if agg.func == AggFunc.COUNT:
                select_exprs.append(pl.len().alias("count"))
            else:
                method = _AGG_FUNC_MAP[agg.func]
                expr = getattr(pl.col(agg.column.name), method)()
                # Alias to avoid duplicate names (e.g., min(salary) + max(salary))
                if len(plan.aggregations) > 1:
                    expr = expr.alias(f"{agg.column.name}_{agg.func.value}")
                select_exprs.append(expr)
        lf = lf.select(select_exprs)

    # 4. Unique
    if plan.unique:
        lf = lf.select(plan.unique.column.name).unique()

    # 5. Sort
    if plan.sort:
        descending = plan.sort.direction == SortDirection.DESC
        lf = lf.sort(plan.sort.column.name, descending=descending)

    # 6. Limit
    if plan.limit:
        if plan.limit.n < 0:
            lf = lf.tail(-plan.limit.n)
        else:
            lf = lf.head(plan.limit.n)

    return lf
