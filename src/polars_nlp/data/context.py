"""Dataset loading utilities shared by CLI, services, and web adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from polars_nlp.schema.metadata import SchemaInfo


@dataclass
class DatasetContext:
    """A loaded dataset plus its profiled schema."""

    df: pl.DataFrame
    schema: SchemaInfo
    source_name: str = "dataset"
    source_path: Path | None = None

    @classmethod
    def from_dataframe(
        cls,
        df: pl.DataFrame,
        source_name: str = "dataset",
    ) -> DatasetContext:
        return cls(df=df, schema=SchemaInfo.from_dataframe(df), source_name=source_name)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        infer_schema_length: int = 10_000,
    ) -> DatasetContext:
        csv_path = Path(path)
        df = pl.read_csv(
            csv_path,
            infer_schema_length=infer_schema_length,
            try_parse_dates=True,
            null_values=["", "null", "NULL", "None"],
        )
        return cls(
            df=df,
            schema=SchemaInfo.from_dataframe(df),
            source_name=csv_path.name,
            source_path=csv_path,
        )
