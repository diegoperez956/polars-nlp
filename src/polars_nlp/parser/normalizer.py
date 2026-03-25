"""Pre-parse text normalization: lowercase, strip filler, expand synonyms."""

from __future__ import annotations

import re

# ── Phase 0: Contractions ────────────────────────────────────────────────────
_CONTRACTIONS: list[tuple[str, str]] = [
    (r"\bwhat'?s\b", "what is"),
    (r"\bwho'?s\b", "who is"),
    (r"\bthere'?s\b", "there is"),
    (r"\bit'?s\b", "it is"),
    (r"\bdon'?t\b", "do not"),
    (r"\bdoesn'?t\b", "does not"),
    (r"\bisn'?t\b", "is not"),
    (r"\baren'?t\b", "are not"),
    (r"\bcan'?t\b", "can not"),
    (r"\bwon'?t\b", "will not"),
]

# ── Phase 1: Question / conversational starters (stripped entirely) ──────────
_STARTER_PATTERNS: list[str] = [
    r"^what (?:is|are)\s+",
    r"^who (?:is|are|was|were)\s+",
    r"^who (?:makes|earns|has|gets|receives|owns)\s+",
    r"^how (?:is|are)\s+",
    r"^tell me (?:about\s+)?",
    r"^can (?:you|i|we)\s+",
    r"^could (?:you|i|we)\s+",
    r"^i (?:want|need) (?:to see\s+|to know\s+)?",
    r"^display\s+",
    r"^describe\s+",
    r"^calculate\s+",
    r"^compute\s+",
    r"^return\s+",
    r"^print\s+",
    # "how old" → strip (leaves "oldest" etc.)
    r"^how old\s+",
    r"^how much\s+",
    # "what <word>" at start when not followed by keyword → strip "what"
    r"^what\s+",
]

# ── Phase 2: Filler phrases (stripped anywhere) ──────────────────────────────
_FILLER_PATTERNS: list[str] = [
    r"\bplease\b",
    r"\bshow me the\b",
    r"\bshow me\b",
    r"\bshow\b",
    r"\bgive me the\b",
    r"\bgive me\b",
    r"\bget me the\b",
    r"\bget me\b",
    r"\bget the\b",
    r"\bget\b",
    r"\blist all the\b",
    r"\blist all\b",
    r"\blist the\b",
    r"\blist\b",
    r"\bfind all the\b",
    r"\bfind all\b",
    r"\bfind the\b",
    r"\bfind\b",
    r"\bof the\b",
    r"\bare there\b",
    r"\bdo we have\b",
    r"\bthat we have\b",
    r"\bthat are\b",
    r"\bwho are\b",
    r"\bthe\b",
]

# ── Phase 3: Noise words (stripped, but carefully — order matters) ───────────
_NOISE_WORDS: list[str] = [
    r"\beveryone\b",
    r"\beverybody\b",
    r"\bpeople\b",
    r"\bearning\b",
    r"\bmaking\b",
    r"\bpersons?\b",
    r"\brecords?\b",
    r"\bentries\b",
    r"\bitems?\b",
    r"\bdata\b",
    r"\bthem\b",
    r"\bthose\b",
    r"\bthese\b",
    r"\bjust\b",
    # keep "only" before keywords
    r"\bonly\b(?!\s+(?:rows|after|before|where|sort|top|count|unique))",
    r"\ba\b",
    r"\ban\b",
]

# ── Phase 4: Multi-word phrase normalization (before synonym pass) ───────────
_PHRASE_MAP: list[tuple[str, str]] = [
    # "how many" → count (must be early)
    (r"\bhow many\b", "count"),
    # "total count" / "total number" → count
    (r"\btotal count\b", "count"),
    (r"\btotal number\b", "count"),
    # "in each" / "for each" / "per" → by
    (r"\bin each\b", "by"),
    (r"\bfor each\b", "by"),
    (r"\bper\b", "by"),
    # Comparison phrases → operators
    (r"\bgreater than\b", "over"),
    (r"\bmore than\b", "over"),
    (r"\babove\b", "over"),
    (r"\bhigher than\b", "over"),
    (r"\bless than\b", "under"),
    (r"\bfewer than\b", "under"),
    (r"\blower than\b", "under"),
    (r"\bbelow\b", "under"),
    (r"\bolder than\b", "over"),
    (r"\byounger than\b", "under"),
    # "not from" / "not in" → negated location
    (r"\bnot from\b", "not_from"),
    (r"\bnot in\b", "not_in"),
    # standard deviation
    (r"\bstandard\s+deviation\b", "std"),
    # "most recurring" / "most common" / "most frequent" → mode-like (→ count by ... sort desc)
    (r"\bmost (?:recurring|common|frequent|popular)\b", "most_common"),
]

# ── Phase 5: Word-level synonyms ────────────────────────────────────────────
_SYNONYMS: dict[str, str] = {
    "avg": "average",
    "mean": "average",
    "total": "sum",
    "minimum": "min",
    "maximum": "max",
    "stdev": "std",
    "stddev": "std",
    "biggest": "largest",
    "greatest": "highest",
    "least": "lowest",
    "smallest": "lowest",
    "asc": "ascending",
    "desc": "descending",
    "==": "equals",
    "!=": "not_equals",
    ">=": "gte",
    "<=": "lte",
    "is": "equals",
    # range / spread
    "range": "spread",
    "mode": "most_common",
}

# Superlative -> sort direction
SUPERLATIVE_MAP: dict[str, str] = {
    "oldest": "desc",
    "youngest": "asc",
    "highest": "desc",
    "lowest": "asc",
    "largest": "desc",
    "smallest": "asc",
    "richest": "desc",
    "poorest": "asc",
    "most": "desc",
    "least": "asc",
}


def normalize(text: str) -> str:
    """Normalize user input for parsing."""
    s = text.strip().lower()

    # Strip trailing punctuation
    s = re.sub(r"[?!.;,]+$", "", s).strip()

    # Expand contractions
    for pattern, replacement in _CONTRACTIONS:
        s = re.sub(pattern, replacement, s)

    # Strip question / conversational starters
    for pattern in _STARTER_PATTERNS:
        s = re.sub(pattern, "", s)

    # Strip filler phrases
    for pattern in _FILLER_PATTERNS:
        s = re.sub(pattern, " ", s)

    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()

    # Strip noise words
    for pattern in _NOISE_WORDS:
        s = re.sub(pattern, " ", s)

    # Collapse whitespace again
    s = re.sub(r"\s+", " ", s).strip()

    # Apply multi-word phrase mappings
    for pattern, replacement in _PHRASE_MAP:
        s = re.sub(pattern, replacement, s)

    # Apply word-level synonyms
    words = s.split()
    result: list[str] = []
    for w in words:
        result.append(_SYNONYMS.get(w, w))
    s = " ".join(result)

    return s.strip()
