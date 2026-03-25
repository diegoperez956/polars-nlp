"""Schema-aware column name resolution with fuzzy matching."""

from __future__ import annotations

import re

from rapidfuzz import fuzz

from polars_nlp.ir.nodes import ColumnRef
from polars_nlp.schema.metadata import SchemaInfo


class AmbiguousColumnError(Exception):
    """Raised when a column reference matches multiple columns above threshold."""

    def __init__(self, text: str, candidates: list[tuple[str, float]]) -> None:
        self.text = text
        self.candidates = candidates
        names = ", ".join(f"'{n}' ({s:.0f}%)" for n, s in candidates)
        super().__init__(f"Ambiguous column '{text}': could be {names}")


class UnresolvedColumnError(Exception):
    """Raised when a column reference cannot be resolved."""

    def __init__(self, text: str, available: list[str]) -> None:
        self.text = text
        self.available = available
        super().__init__(f"Cannot resolve column '{text}'. Available: {', '.join(available)}")


def _singularize(word: str) -> str:
    """Naive English singularization."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"  # cities → city
    if word.endswith("ses") or word.endswith("xes") or word.endswith("zes"):
        return word[:-2]  # boxes → box
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]  # names → name
    return word


def _normalize(name: str) -> str:
    """Normalize a name for comparison: lowercase, strip spaces/underscores, singularize."""
    s = name.lower().strip()
    s = re.sub(r"[\s_]+", "", s)
    s = _singularize(s)
    return s


def resolve_column(
    text: str,
    schema: SchemaInfo,
    threshold: float = 70.0,
) -> ColumnRef:
    """Resolve a user-provided column reference against the schema.

    Resolution order:
    1. Exact match
    2. Case-insensitive match
    3. Normalized match (strip underscores/spaces, singularize)
    4. Fuzzy match via rapidfuzz
    """
    col_names = schema.column_names
    clean = text.strip()

    # 1. Exact match
    if clean in col_names:
        return ColumnRef(name=clean, original_text=text, confidence=1.0)

    # 2. Case-insensitive match
    lower = clean.lower()
    for name in col_names:
        if name.lower() == lower:
            return ColumnRef(name=name, original_text=text, confidence=1.0)

    # 3. Normalized match
    norm_input = _normalize(clean)
    for name in col_names:
        if _normalize(name) == norm_input:
            return ColumnRef(name=name, original_text=text, confidence=0.95)

    # 3b. Substring/contains match — "name" matches "last_name", "first_name", etc.
    # Prefer shorter column names (more specific match)
    substring_matches = [n for n in col_names if lower in n.lower() or n.lower() in lower]
    if len(substring_matches) == 1:
        return ColumnRef(name=substring_matches[0], original_text=text, confidence=0.85)
    if len(substring_matches) > 1:
        # Pick the shortest (most specific) match
        best = min(substring_matches, key=len)
        return ColumnRef(name=best, original_text=text, confidence=0.8)

    # 4. Fuzzy match
    scored: list[tuple[str, float]] = []
    for name in col_names:
        score = fuzz.ratio(lower, name.lower())
        if score >= threshold:
            scored.append((name, score))

    scored.sort(key=lambda x: x[1], reverse=True)

    if not scored:
        raise UnresolvedColumnError(text, col_names)

    # If top two scores are very close, it's ambiguous
    if len(scored) >= 2 and scored[0][1] - scored[1][1] < 10:
        raise AmbiguousColumnError(text, scored[:3])

    best_name, best_score = scored[0]
    return ColumnRef(name=best_name, original_text=text, confidence=best_score / 100.0)
