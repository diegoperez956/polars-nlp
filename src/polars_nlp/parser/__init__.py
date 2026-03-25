"""Query parsing: normalize -> parse -> transform to IR."""

from __future__ import annotations

from lark import UnexpectedInput
from lark.exceptions import VisitError

from polars_nlp.ir.nodes import QueryPlan
from polars_nlp.parser.grammar import parser
from polars_nlp.parser.normalizer import normalize
from polars_nlp.parser.transformer import QueryTransformer
from polars_nlp.schema.metadata import SchemaInfo
from polars_nlp.schema.resolver import AmbiguousColumnError, UnresolvedColumnError


class ParseError(Exception):
    """Raised when a query cannot be parsed."""

    def __init__(self, query: str, detail: str) -> None:
        self.query = query
        self.detail = detail
        super().__init__(f"Cannot parse '{query}': {detail}")


def parse_query(text: str, schema: SchemaInfo) -> QueryPlan:
    """Parse a natural language query into an IR QueryPlan.

    Steps: normalize text -> Lark parse -> transform to IR with schema resolution.
    """
    normalized = normalize(text)
    if not normalized:
        raise ParseError(text, "empty query after normalization")

    try:
        tree = parser.parse(normalized)
    except UnexpectedInput as e:
        raise ParseError(text, str(e)) from e

    try:
        transformer = QueryTransformer(schema=schema, source=text)
        plan = transformer.transform(tree)
    except VisitError as e:
        # Unwrap resolver errors from VisitError
        cause = e.orig_exc
        if isinstance(cause, (UnresolvedColumnError, AmbiguousColumnError)):
            raise ParseError(text, str(cause)) from e
        raise ParseError(text, str(e)) from e
    except (UnresolvedColumnError, AmbiguousColumnError, ValueError) as e:
        raise ParseError(text, str(e)) from e

    return plan
