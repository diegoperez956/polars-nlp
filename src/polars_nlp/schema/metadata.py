"""Schema metadata and lightweight semantic profiling for DataFrames."""

from __future__ import annotations

import re
from dataclasses import dataclass

import polars as pl
from rapidfuzz import fuzz

_LOCATION_HINTS = {
    "area",
    "branch",
    "city",
    "country",
    "county",
    "district",
    "geo",
    "hq",
    "location",
    "market",
    "metro",
    "office",
    "region",
    "state",
    "territory",
    "town",
    "zipcode",
    "zip_code",
}
_PERSON_HINTS = {
    "agent",
    "assignee",
    "contact",
    "customer",
    "employee",
    "manager",
    "name",
    "owner",
    "person",
    "rep",
    "representative",
    "seller",
    "user",
}
_CATEGORY_HINTS = {
    "category",
    "department",
    "group",
    "industry",
    "segment",
    "stage",
    "status",
    "team",
    "tier",
    "type",
}
_MONEY_HINTS = {
    "amount",
    "arr",
    "cost",
    "income",
    "mrr",
    "pay",
    "price",
    "rate",
    "revenue",
    "salary",
    "value",
    "wage",
}
_AGE_HINTS = {"age", "ages", "years"}
_BIRTH_HINTS = {"birth", "birthday", "dob", "born"}
_EVENT_TIME_HINTS = {"created", "ended", "signed", "started", "time", "timestamp", "updated"}


def _tokenize_name(name: str) -> set[str]:
    tokens = re.split(r"[_\s]+", name.lower().strip())
    return {token for token in tokens if token}


def _normalize_value(value: str) -> str:
    return re.sub(r"\s+", " ", value.lower().strip())


@dataclass(frozen=True)
class ColumnMeta:
    """Metadata and inferred semantics for a single DataFrame column."""

    name: str
    dtype: pl.DataType
    roles: tuple[str, ...] = ()
    sample_values: tuple[str, ...] = ()
    value_vocabulary: frozenset[str] = frozenset()
    distinct_ratio: float = 0.0

    def has_role(self, role: str) -> bool:
        return role in self.roles


@dataclass
class SchemaInfo:
    """Complete schema metadata for a DataFrame, including semantic hints."""

    columns: tuple[ColumnMeta, ...]

    @classmethod
    def from_dataframe(
        cls,
        df: pl.DataFrame,
        sample_size: int = 250,
        vocabulary_size: int = 500,
    ) -> SchemaInfo:
        cols = tuple(
            _build_column_meta(
                name=name,
                dtype=dtype,
                series=df.get_column(name),
                sample_size=sample_size,
                vocabulary_size=vocabulary_size,
            )
            for name, dtype in df.schema.items()
        )
        return cls(columns=cols)

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def get_column(self, name: str) -> ColumnMeta | None:
        for c in self.columns:
            if c.name == name:
                return c
        return None

    def columns_with_role(self, role: str) -> list[ColumnMeta]:
        return [column for column in self.columns if column.has_role(role)]

    def date_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.dtype in (pl.Date, pl.Datetime)]

    def numeric_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.dtype.is_numeric()]

    def best_numeric_column(self, preferred_roles: tuple[str, ...] = ()) -> ColumnMeta | None:
        return _best_column(
            [column for column in self.columns if column.dtype.is_numeric()],
            preferred_roles=preferred_roles,
        )

    def best_temporal_column(self, preferred_roles: tuple[str, ...] = ()) -> ColumnMeta | None:
        return _best_column(
            [column for column in self.columns if column.dtype in (pl.Date, pl.Datetime)],
            preferred_roles=preferred_roles or ("temporal",),
        )

    def best_string_column(
        self,
        preferred_roles: tuple[str, ...] = (),
        exclude_roles: tuple[str, ...] = (),
    ) -> ColumnMeta | None:
        candidates = [
            column
            for column in self.columns
            if column.dtype == pl.String and not any(role in column.roles for role in exclude_roles)
        ]
        return _best_column(candidates, preferred_roles=preferred_roles)

    def match_value_to_column(
        self,
        value: str,
        preferred_roles: tuple[str, ...] = (),
    ) -> ColumnMeta | None:
        normalized = _normalize_value(value)
        if not normalized:
            return None

        scored: list[tuple[float, ColumnMeta]] = []
        for column in self.columns:
            if column.dtype != pl.String or not column.value_vocabulary:
                continue

            score = 0.0
            if normalized in column.value_vocabulary:
                score = 0.88
            else:
                fuzzy_score = max(
                    (fuzz.ratio(normalized, candidate) for candidate in column.value_vocabulary),
                    default=0.0,
                )
                if fuzzy_score >= 92.0:
                    score = (fuzzy_score / 100.0) * 0.72

            if score == 0.0:
                continue

            score += 0.07 * sum(1 for role in preferred_roles if role in column.roles)
            if "category" in column.roles:
                score += 0.03
            if "identifier_like" in column.roles:
                score -= 0.04

            scored.append((score, column))

        if not scored:
            return None

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][1]


def _build_column_meta(
    name: str,
    dtype: pl.DataType,
    series: pl.Series,
    sample_size: int,
    vocabulary_size: int,
) -> ColumnMeta:
    non_null = series.drop_nulls()
    sample_values = _sample_values(non_null, dtype, sample_size)
    distinct_ratio = _distinct_ratio(non_null)
    roles = tuple(
        sorted(
            _infer_roles(
                name=name,
                dtype=dtype,
                sample_values=sample_values,
                distinct_ratio=distinct_ratio,
            )
        )
    )
    value_vocabulary = _build_value_vocabulary(non_null, dtype, vocabulary_size)
    return ColumnMeta(
        name=name,
        dtype=dtype,
        roles=roles,
        sample_values=sample_values,
        value_vocabulary=value_vocabulary,
        distinct_ratio=distinct_ratio,
    )


def _sample_values(series: pl.Series, dtype: pl.DataType, sample_size: int) -> tuple[str, ...]:
    if len(series) == 0:
        return ()
    values = series.head(min(sample_size, 5)).to_list()
    if dtype in (pl.Date, pl.Datetime):
        return tuple(str(value) for value in values)
    return tuple(str(value) for value in values[:5])


def _build_value_vocabulary(
    series: pl.Series,
    dtype: pl.DataType,
    vocabulary_size: int,
) -> frozenset[str]:
    if dtype != pl.String or len(series) == 0:
        return frozenset()

    unique_values = (
        series.cast(pl.String).unique(maintain_order=True).head(vocabulary_size).to_list()
    )
    return frozenset(_normalize_value(str(value)) for value in unique_values if str(value).strip())


def _distinct_ratio(series: pl.Series) -> float:
    if len(series) == 0:
        return 0.0
    return float(series.n_unique()) / float(len(series))


def _infer_roles(
    name: str,
    dtype: pl.DataType,
    sample_values: tuple[str, ...],
    distinct_ratio: float,
) -> set[str]:
    tokens = _tokenize_name(name)
    roles: set[str] = set()

    if dtype.is_numeric():
        roles.add("measure")
        if tokens & _AGE_HINTS:
            roles.add("age")
        if tokens & _MONEY_HINTS:
            roles.add("money")
        return roles

    if dtype in (pl.Date, pl.Datetime):
        roles.add("temporal")
        if tokens & _BIRTH_HINTS:
            roles.add("birth_date")
        if tokens & _EVENT_TIME_HINTS:
            roles.add("event_time")
        return roles

    if dtype == pl.String:
        roles.add("dimension")
        if tokens & _LOCATION_HINTS:
            roles.add("location")
        if tokens & _PERSON_HINTS:
            roles.add("entity")
            if "name" in tokens or {"first", "last"} & tokens:
                roles.add("person_name")
        if tokens & _CATEGORY_HINTS:
            roles.add("category")
        if distinct_ratio <= 0.35:
            roles.add("category")
        if distinct_ratio >= 0.9 and len(sample_values) >= 3:
            roles.add("identifier_like")

    return roles


def _best_column(
    columns: list[ColumnMeta],
    preferred_roles: tuple[str, ...] = (),
) -> ColumnMeta | None:
    if not columns:
        return None

    scored: list[tuple[float, ColumnMeta]] = []
    for column in columns:
        score = 0.35
        score += 0.22 * sum(1 for role in preferred_roles if role in column.roles)
        if "measure" in column.roles:
            score += 0.03
        if "category" in column.roles:
            score += 0.04
        if "identifier_like" in column.roles:
            score -= 0.06
        scored.append((score, column))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]
