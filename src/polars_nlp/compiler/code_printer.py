"""Generate human-readable Polars code from an IR QueryPlan."""

from __future__ import annotations

from polars_nlp.ir.nodes import (
    AggFunc,
    Filter,
    FilterExpr,
    FilterOp,
    LogicalOp,
    QueryPlan,
    SortDirection,
)

_AGG_METHOD: dict[AggFunc, str] = {
    AggFunc.MEAN: "mean",
    AggFunc.SUM: "sum",
    AggFunc.COUNT: "len",
    AggFunc.MIN: "min",
    AggFunc.MAX: "max",
    AggFunc.STD: "std",
    AggFunc.MEDIAN: "median",
}

_FILTER_OP_STR: dict[FilterOp, str] = {
    FilterOp.EQ: "==",
    FilterOp.NE: "!=",
    FilterOp.GT: ">",
    FilterOp.GE: ">=",
    FilterOp.LT: "<",
    FilterOp.LE: "<=",
}


def _format_value(f: Filter) -> str:
    if f.value.inferred_type == "date":
        return f'datetime.date.fromisoformat("{f.value.value}")'
    if f.value.inferred_type in ("int", "float"):
        return str(f.value.value)
    return f'"{f.value.value}"'


def _format_filter_expr(expr: FilterExpr) -> str:
    if isinstance(expr, Filter):
        val_str = _format_value(expr)
        op_str = _FILTER_OP_STR[expr.op]
        return f'(pl.col("{expr.column.name}") {op_str} {val_str})'

    joiner = " & " if expr.operator == LogicalOp.AND else " | "
    inner = joiner.join(_format_filter_expr(clause) for clause in expr.clauses)
    return f"({inner})"


def plan_to_code(plan: QueryPlan) -> str:
    """Convert a QueryPlan to a human-readable Polars code string."""
    parts: list[str] = ["df"]

    # Filters
    if plan.filter_expr is not None:
        parts.append(f".filter({_format_filter_expr(plan.filter_expr)})")
    else:
        for f in plan.filters:
            val_str = _format_value(f)
            op_str = _FILTER_OP_STR[f.op]
            parts.append(f'.filter(pl.col("{f.column.name}") {op_str} {val_str})')

    # Group-by + aggregations
    if plan.group_by and plan.aggregations:
        group_cols = ", ".join(f'"{c.name}"' for c in plan.group_by.columns)
        agg_parts: list[str] = []
        for agg in plan.aggregations:
            if agg.func == AggFunc.COUNT:
                agg_parts.append('pl.len().alias("count")')
            else:
                method = _AGG_METHOD[agg.func]
                agg_parts.append(f'pl.col("{agg.column.name}").{method}()')
        agg_str = ", ".join(agg_parts)
        parts.append(f".group_by({group_cols}).agg({agg_str})")

    # Standalone aggregations
    elif plan.aggregations and not plan.group_by:
        select_parts: list[str] = []
        multi = len(plan.aggregations) > 1
        for agg in plan.aggregations:
            if agg.func == AggFunc.COUNT:
                select_parts.append('pl.len().alias("count")')
            else:
                method = _AGG_METHOD[agg.func]
                expr = f'pl.col("{agg.column.name}").{method}()'
                if multi:
                    alias = f"{agg.column.name}_{agg.func.value}"
                    expr += f'.alias("{alias}")'
                select_parts.append(expr)
        parts.append(f".select({', '.join(select_parts)})")

    # Unique
    if plan.unique:
        parts.append(f'.select("{plan.unique.column.name}").unique()')

    # Sort
    if plan.sort:
        desc = plan.sort.direction == SortDirection.DESC
        parts.append(f'.sort("{plan.sort.column.name}", descending={desc})')

    # Limit
    if plan.limit:
        if plan.limit.n < 0:
            parts.append(f".tail({-plan.limit.n})")
        else:
            parts.append(f".head({plan.limit.n})")

    return "".join(parts)
