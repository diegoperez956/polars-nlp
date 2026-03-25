"""Tests for schema column resolution."""

from __future__ import annotations

import pytest

from polars_nlp.schema.metadata import SchemaInfo
from polars_nlp.schema.resolver import (
    UnresolvedColumnError,
    resolve_column,
)


def test_exact_match(schema: SchemaInfo) -> None:
    ref = resolve_column("age", schema)
    assert ref.name == "age"
    assert ref.confidence == 1.0


def test_case_insensitive(schema: SchemaInfo) -> None:
    ref = resolve_column("Age", schema)
    assert ref.name == "age"
    assert ref.confidence == 1.0


def test_normalized_underscore_spaces(schema: SchemaInfo) -> None:
    ref = resolve_column("first name", schema)
    assert ref.name == "first_name"
    assert ref.confidence == 0.95


def test_normalized_plural(schema: SchemaInfo) -> None:
    ref = resolve_column("last names", schema)
    assert ref.name == "last_name"
    assert ref.confidence == 0.95


def test_fuzzy_match(schema: SchemaInfo) -> None:
    ref = resolve_column("salar", schema)
    assert ref.name == "salary"
    assert ref.confidence > 0.7


def test_unresolved_raises(schema: SchemaInfo) -> None:
    with pytest.raises(UnresolvedColumnError):
        resolve_column("zzzznotacolumn", schema)


def test_date_of_birth_exact(schema: SchemaInfo) -> None:
    ref = resolve_column("date_of_birth", schema)
    assert ref.name == "date_of_birth"
    assert ref.confidence == 1.0
