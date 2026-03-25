"""Serialize IR nodes to dictionaries for audit display."""

from __future__ import annotations

import dataclasses
from enum import Enum
from typing import Any

from polars_nlp.ir.nodes import QueryPlan


def _serialize_value(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _serialize_value(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _serialize_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize_value(item) for item in obj]
    return obj


def serialize_plan(plan: QueryPlan) -> dict[str, Any]:
    """Convert a QueryPlan to a JSON-serializable dictionary."""
    return _serialize_value(plan)
