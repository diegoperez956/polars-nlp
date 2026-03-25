"""Schema metadata types for DataFrame introspection."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class ColumnMeta:
    """Metadata about a single DataFrame column."""

    name: str
    dtype: pl.DataType


@dataclass
class SchemaInfo:
    """Complete schema metadata for a DataFrame."""

    columns: tuple[ColumnMeta, ...]

    @classmethod
    def from_dataframe(cls, df: pl.DataFrame) -> SchemaInfo:
        cols = tuple(ColumnMeta(name=name, dtype=dtype) for name, dtype in df.schema.items())
        return cls(columns=cols)

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def get_column(self, name: str) -> ColumnMeta | None:
        for c in self.columns:
            if c.name == name:
                return c
        return None

    def date_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.dtype in (pl.Date, pl.Datetime)]

    def numeric_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.dtype.is_numeric()]
