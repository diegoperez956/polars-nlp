"""Lark EBNF grammar for polars-nlp query language."""

from lark import Lark

GRAMMAR = r"""
start: refinement? operation

refinement: "now" "only"? -> refinement

// Order matters: more specific rules first
operation: group_agg_query
         | count_by_query
         | count_all_query
         | most_common_query
         | spread_query
         | filtered_agg_query
         | agg_query
         | top_n_query
         | superlative_query
         | bottom_n_query
         | head_query
         | tail_query
         | filter_query
         | sort_query
         | unique_query
         | select_query

// ── Aggregations ──────────────────────────────────────────────────
group_agg_query: AGG_FUNC "of"? col_ref "by" col_ref
agg_query: AGG_FUNC "of"? col_ref
count_by_query: "count" "by" col_ref
count_all_query: "count"

// "most_common city" → count by city, sort desc
// "most common city", "top 5 most common cities"
most_common_query: ("top" NUMBER)? "most_common" col_ref

// "salary spread" / "spread of age" → min + max
spread_query: col_ref "spread" | "spread" "of"? col_ref

// "average salary for hispanic" → filter + agg (value inferred against string columns)
filtered_agg_query: AGG_FUNC "of"? col_ref "for" agg_filter_expr

// ── Top / Bottom / Head / Tail ────────────────────────────────────
top_n_query: "top" NUMBER SUPERLATIVE? col_ref?

// "oldest", "youngest 3", "oldest 10 people"
superlative_query: SUPERLATIVE NUMBER? col_ref?

// "bottom 5 by salary", "bottom 3"
bottom_n_query: "bottom" NUMBER ("by" col_ref)?

// "first 10 rows", "first 10"
head_query: "first" NUMBER "rows"?

// "last 5 rows", "last 5"
tail_query: "last" NUMBER "rows"?

// ── Filters ───────────────────────────────────────────────────────
filter_query: "rows"? filter_expr

filter_expr: filter_term ("or" filter_term)*
filter_term: filter_atom ("and"? filter_atom)*
agg_filter_expr: agg_filter_term ("or" agg_filter_term)* -> filter_expr
agg_filter_term: agg_filter_atom ("and"? agg_filter_atom)* -> filter_term

filter_atom: filter_after
           | filter_before
           | filter_compare
           | between_filter
           | comparison_filter
           | negation_location_filter
           | location_filter
           | born_after_filter
           | born_before_filter

agg_filter_atom: filter_atom
               | inferred_value_filter

filter_after: "after" value
filter_before: "before" value
filter_compare: ("where")? col_ref COMPARE_OP value

// "between 25 and 35", "age between 25 and 35"
between_filter: col_ref? "between" value "and" value

// "over 30", "salary over 80000", "age under 25"
comparison_filter: col_ref? COMP_OP value

// "in New York", "from Houston"
location_filter: ("in" | "from") value

// "not_from New York", "not_in Houston"
negation_location_filter: ("not_from" | "not_in") value

// "born after 1995", "born before 1980"
born_after_filter: "born" "after" value
born_before_filter: "born" "before" value

inferred_value_filter: value

// ── Sort / Unique / Select ────────────────────────────────────────
sort_query: "sort" "by" col_ref DIRECTION?

unique_query: "unique" col_ref

select_query: col_ref

// ── Column references and values ──────────────────────────────────
col_ref: COL_WORD+
value: DATE | NUMBER | COL_WORD+

// ── Terminals ─────────────────────────────────────────────────────
AGG_FUNC: "average" | "sum" | "min" | "max" | "std" | "count" | "median"
COMPARE_OP: "equals" | "not_equals" | "gte" | "lte" | ">" | "<"
COMP_OP: "over" | "under"
DIRECTION: "ascending" | "descending"
SUPERLATIVE: "oldest" | "youngest" | "highest" | "lowest" | "largest" | "smallest" | "richest" | "poorest" | "most" | "least"

DATE: /\d{4}-\d{2}-\d{2}/
NUMBER: /\d+/
COL_WORD: /(?!(?:by|where|after|before|ascending|descending|sort|top|bottom|unique|rows|now|only|equals|not_equals|average|sum|min|max|std|count|median|oldest|youngest|highest|lowest|largest|smallest|richest|poorest|gte|lte|over|under|between|and|or|in|from|not_from|not_in|born|most|least|for|spread|most_common)(?:\s|$))[a-zA-Z_][a-zA-Z0-9_]*/

%ignore /\s+/
"""

parser = Lark(GRAMMAR, parser="earley", ambiguity="resolve")
