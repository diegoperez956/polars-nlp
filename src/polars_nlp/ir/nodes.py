"""Intermediate representation nodes for query plans."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class AggFunc(Enum):
    MEAN = "mean"
    SUM = "sum"
    COUNT = "count"
    MIN = "min"
    MAX = "max"
    STD = "std"
    MEDIAN = "median"


class SortDirection(Enum):
    ASC = "ascending"
    DESC = "descending"


class FilterOp(Enum):
    EQ = "eq"
    NE = "ne"
    GT = "gt"
    GE = "ge"
    LT = "lt"
    LE = "le"


class LogicalOp(Enum):
    AND = "and"
    OR = "or"


@dataclass(frozen=True)
class ColumnRef:
    """A resolved reference to a DataFrame column."""

    name: str
    original_text: str
    confidence: float = 1.0


@dataclass(frozen=True)
class LiteralValue:
    """A literal value extracted from user input."""

    value: str | int | float
    inferred_type: str  # "string", "int", "float", "date", "datetime"


@dataclass(frozen=True)
class Aggregation:
    func: AggFunc
    column: ColumnRef


@dataclass(frozen=True)
class Filter:
    column: ColumnRef
    op: FilterOp
    value: LiteralValue


@dataclass(frozen=True)
class FilterGroup:
    operator: LogicalOp
    clauses: tuple[FilterExpr, ...]


FilterExpr = Filter | FilterGroup


@dataclass(frozen=True)
class Sort:
    column: ColumnRef
    direction: SortDirection = SortDirection.ASC


@dataclass(frozen=True)
class Limit:
    n: int


@dataclass(frozen=True)
class GroupBy:
    columns: tuple[ColumnRef, ...]


@dataclass(frozen=True)
class Unique:
    column: ColumnRef


@dataclass(frozen=True)
class QueryPlan:
    """Top-level IR node representing a complete query."""

    source: str
    aggregations: tuple[Aggregation, ...] = ()
    filters: tuple[Filter, ...] = ()
    filter_expr: FilterExpr | None = None
    group_by: GroupBy | None = None
    sort: Sort | None = None
    limit: Limit | None = None
    unique: Unique | None = None
    is_refinement: bool = False

    def merge(self, other: QueryPlan) -> QueryPlan:
        """Merge another plan into this one (for session refinement)."""
        current_filters = self.filter_expr or combine_filter_exprs(LogicalOp.AND, *self.filters)
        incoming_filters = other.filter_expr or combine_filter_exprs(LogicalOp.AND, *other.filters)
        merged_filter_expr = combine_filter_exprs(LogicalOp.AND, current_filters, incoming_filters)
        return QueryPlan(
            source=other.source,
            aggregations=other.aggregations or self.aggregations,
            filters=collect_filter_leaves(merged_filter_expr),
            filter_expr=merged_filter_expr,
            group_by=other.group_by if other.group_by is not None else self.group_by,
            sort=other.sort if other.sort is not None else self.sort,
            limit=other.limit if other.limit is not None else self.limit,
            unique=other.unique if other.unique is not None else self.unique,
        )


def combine_filter_exprs(operator: LogicalOp, *exprs: FilterExpr | None) -> FilterExpr | None:
    """Combine filter expressions and flatten groups with the same logical operator."""
    clauses: list[FilterExpr] = []
    for expr in exprs:
        if expr is None:
            continue
        if isinstance(expr, FilterGroup) and expr.operator == operator:
            clauses.extend(expr.clauses)
        else:
            clauses.append(expr)

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return FilterGroup(operator=operator, clauses=tuple(clauses))


def collect_filter_leaves(expr: FilterExpr | None) -> tuple[Filter, ...]:
    """Flatten a filter expression into its leaf filters for audit display."""
    if expr is None:
        return ()
    if isinstance(expr, Filter):
        return (expr,)

    leaves: list[Filter] = []
    for clause in expr.clauses:
        leaves.extend(collect_filter_leaves(clause))
    return tuple(leaves)
