"""Shared test fixtures."""

from __future__ import annotations

import polars as pl
import pytest

from polars_nlp.demo.dataset import build_demo_dataframe
from polars_nlp.schema.metadata import SchemaInfo


@pytest.fixture
def demo_df() -> pl.DataFrame:
    return build_demo_dataframe()


@pytest.fixture
def schema(demo_df: pl.DataFrame) -> SchemaInfo:
    return SchemaInfo.from_dataframe(demo_df)
