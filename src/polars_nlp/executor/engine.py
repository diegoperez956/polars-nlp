"""Execute compiled Polars queries and return results."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from polars_nlp.compiler.code_printer import plan_to_code
from polars_nlp.compiler.polars_compiler import compile_plan
from polars_nlp.ir.nodes import Filter, FilterExpr, LogicalOp, QueryPlan
from polars_nlp.ir.serializer import serialize_plan


@dataclass
class QueryResult:
    """Complete result of a query execution, including audit information."""

    query: str
    intent: str
    resolved_columns: list[dict[str, object]]
    plan_dict: dict[str, object]
    generated_code: str
    result_df: pl.DataFrame


def _describe_intent(plan: QueryPlan) -> str:
    """Generate a human-readable description of the query intent."""
    parts: list[str] = []

    if plan.filter_expr is not None:
        parts.append(f"filter {_describe_filter_expr(plan.filter_expr)}")
    elif plan.filters:
        for f in plan.filters:
            parts.append(f"filter {f.column.name} {f.op.value} {f.value.value}")

    if plan.group_by and plan.aggregations:
        group_names = ", ".join(c.name for c in plan.group_by.columns)
        agg_descs = ", ".join(f"{a.func.value}({a.column.name})" for a in plan.aggregations)
        parts.append(f"{agg_descs} grouped by {group_names}")
    elif plan.aggregations:
        agg_descs = ", ".join(f"{a.func.value}({a.column.name})" for a in plan.aggregations)
        parts.append(agg_descs)

    if plan.unique:
        parts.append(f"unique values of {plan.unique.column.name}")

    if plan.sort:
        parts.append(f"sort by {plan.sort.column.name} {plan.sort.direction.value}")

    if plan.limit:
        parts.append(f"limit to {plan.limit.n} rows")

    if plan.is_refinement:
        parts.insert(0, "[refinement]")

    return " -> ".join(parts) if parts else "select all"


def _describe_filter_expr(expr: FilterExpr) -> str:
    if isinstance(expr, Filter):
        return f"{expr.column.name} {expr.op.value} {expr.value.value}"

    joiner = f" {expr.operator.value} "
    inner = joiner.join(_describe_filter_expr(clause) for clause in expr.clauses)
    if expr.operator == LogicalOp.OR:
        return f"({inner})"
    return inner


def _extract_resolved_columns(plan: QueryPlan) -> list[dict[str, object]]:
    """Extract all resolved column references from the plan for display."""
    cols: list[dict[str, object]] = []
    seen: set[str] = set()

    def add(name: str, original: str, confidence: float) -> None:
        if name not in seen:
            seen.add(name)
            cols.append(
                {
                    "column": name,
                    "matched_from": original,
                    "confidence": confidence,
                }
            )

    for agg in plan.aggregations:
        add(agg.column.name, agg.column.original_text, agg.column.confidence)

    for f in plan.filters:
        add(f.column.name, f.column.original_text, f.column.confidence)

    if plan.group_by:
        for c in plan.group_by.columns:
            add(c.name, c.original_text, c.confidence)

    if plan.sort:
        add(plan.sort.column.name, plan.sort.column.original_text, plan.sort.column.confidence)

    if plan.unique:
        c = plan.unique.column
        add(c.name, c.original_text, c.confidence)

    return cols


def execute(plan: QueryPlan, df: pl.DataFrame) -> QueryResult:
    """Execute a QueryPlan against a DataFrame and return the full result."""
    lf = compile_plan(plan, df)
    result_df = lf.collect()

    return QueryResult(
        query=plan.source,
        intent=_describe_intent(plan),
        resolved_columns=_extract_resolved_columns(plan),
        plan_dict=serialize_plan(plan),
        generated_code=plan_to_code(plan),
        result_df=result_df,
    )
