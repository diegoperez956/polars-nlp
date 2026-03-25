"""Reusable chat/session API for embedding polars-nlp in any backend."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any

from polars_nlp.data.context import DatasetContext
from polars_nlp.executor.engine import QueryResult, execute
from polars_nlp.ir.nodes import AggFunc, QueryPlan, SortDirection
from polars_nlp.parser import parse_query


@dataclass
class ChatResponse:
    """User-facing response for conversational clients."""

    message: str
    row_count: int
    columns: list[str]
    preview_rows: list[dict[str, object]]
    source_name: str
    result: QueryResult

    def to_dict(self, include_audit: bool = False) -> dict[str, object]:
        payload: dict[str, object] = {
            "message": self.message,
            "row_count": self.row_count,
            "columns": self.columns,
            "preview_rows": self.preview_rows,
            "source_name": self.source_name,
        }
        if include_audit:
            payload["audit"] = {
                "query": self.result.query,
                "intent": self.result.intent,
                "resolved_columns": self.result.resolved_columns,
                "plan": self.result.plan_dict,
                "generated_code": self.result.generated_code,
            }
        return payload


class DataChatSession:
    """Stateful conversational session over a profiled dataset."""

    def __init__(self, dataset: DatasetContext) -> None:
        self.dataset = dataset
        self.session_plan: QueryPlan | None = None
        self.previous_plan: QueryPlan | None = None

    @classmethod
    def from_csv(cls, path: str) -> DataChatSession:
        return cls(DatasetContext.from_csv(path))

    @classmethod
    def from_dataframe(cls, df: Any, source_name: str = "dataset") -> DataChatSession:
        return cls(DatasetContext.from_dataframe(df, source_name=source_name))

    def ask(self, text: str) -> ChatResponse:
        plan = parse_query(text, self.dataset.schema)
        if plan.is_refinement and self.session_plan is not None:
            plan = self.session_plan.merge(plan)

        result = execute(plan, self.dataset.df)
        self.previous_plan = self.session_plan
        self.session_plan = plan
        return ChatResponse(
            message=_render_message(plan, result),
            row_count=result.result_df.height,
            columns=result.result_df.columns,
            preview_rows=_preview_rows(result.result_df),
            source_name=self.dataset.source_name,
            result=result,
        )

    def reset(self) -> None:
        self.session_plan = None
        self.previous_plan = None

    def undo(self) -> bool:
        if self.previous_plan is None:
            return False
        self.session_plan = self.previous_plan
        self.previous_plan = None
        return True

    def schema_summary(self) -> list[dict[str, object]]:
        return [
            {
                "name": column.name,
                "dtype": str(column.dtype),
                "roles": list(column.roles),
                "examples": list(column.sample_values),
            }
            for column in self.dataset.schema.columns
        ]


def _render_message(plan: QueryPlan, result: QueryResult) -> str:
    df = result.result_df
    if df.is_empty():
        return "I didn't find any matching rows for that."

    if plan.aggregations and not plan.group_by:
        if len(plan.aggregations) == 1:
            agg = plan.aggregations[0]
            value = df.row(0)[0]
            if agg.func == AggFunc.COUNT:
                return f"There are {_format_scalar(value)} matching rows."

            label = _aggregation_label(agg.func)
            column_name = _pretty_name(agg.column.name)
            return f"{label} {column_name} is {_format_scalar(value)}."

        parts = [
            (
                f"{_aggregation_label(agg.func)} {_pretty_name(agg.column.name)} "
                f"is {_format_scalar(df.row(0)[index])}"
            )
            for index, agg in enumerate(plan.aggregations)
        ]
        return "; ".join(parts) + "."

    if plan.group_by and plan.aggregations:
        group_names = ", ".join(_pretty_name(column.name) for column in plan.group_by.columns)
        return f"I grouped the results by {group_names}. Here are the values."

    if plan.unique:
        return (
            f"I found {df.height} unique {_pretty_name(plan.unique.column.name)} "
            f"value{'s' if df.height != 1 else ''}."
        )

    if plan.sort and plan.limit and df.height == 1:
        direction = "highest" if plan.sort.direction == SortDirection.DESC else "lowest"
        return f"Here is the {direction} {_pretty_name(plan.sort.column.name)} row."

    if plan.sort and plan.limit:
        direction = "top" if plan.sort.direction == SortDirection.DESC else "bottom"
        return (
            f"Here are the {direction} {df.height} rows by "
            f"{_pretty_name(plan.sort.column.name)}."
        )

    if plan.filters:
        return f"I found {df.height} matching rows."

    if plan.limit:
        return f"Here are {df.height} rows."

    return f"I found {df.height} rows."


def _aggregation_label(func: AggFunc) -> str:
    mapping = {
        AggFunc.MEAN: "The average",
        AggFunc.SUM: "The total",
        AggFunc.COUNT: "The count for",
        AggFunc.MIN: "The minimum",
        AggFunc.MAX: "The maximum",
        AggFunc.STD: "The standard deviation for",
        AggFunc.MEDIAN: "The median",
    }
    return mapping[func]


def _pretty_name(name: str) -> str:
    return name.replace("_", " ")


def _preview_rows(df: Any, limit: int = 10) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for record in df.head(limit).to_dicts():
        rows.append({key: _json_safe(value) for key, value in record.items()})
    return rows


def _json_safe(value: object) -> object:
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return value


def _format_scalar(value: object) -> str:
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, datetime.datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    if isinstance(value, datetime.date):
        return value.isoformat()
    return str(value)
