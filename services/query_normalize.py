"""Normalize and validate free-text user queries before routing."""

from __future__ import annotations

import re
import unicodedata

_UNICODE_WHITESPACE = re.compile(
    r"[\u00a0\u1680\u2000-\u200b\u202f\u205f\u3000\t\n\r\f\v]+"
)
_PUNCT_ONLY = re.compile(r"^[\W_]+$", re.UNICODE)


def normalize_user_query(text: str) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = _UNICODE_WHITESPACE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def is_plausible_question(text: str) -> bool:
    n = normalize_user_query(text)
    if not n:
        return False
    if not re.search(r"[a-zA-Z]", n):
        return False
    compact = n.replace(" ", "")
    if compact and _PUNCT_ONLY.match(compact):
        return False
    return True


def validate_user_query(
    text: str,
    *,
    max_length: int,
    field: str = "question",
) -> str:
    normalized = normalize_user_query(text)
    if not normalized:
        raise ValueError(f"{field} must not be empty")
    if len(normalized) > max_length:
        raise ValueError(f"{field} must be at most {max_length} characters")
    if not is_plausible_question(normalized):
        raise ValueError(f"{field} must contain readable text (not punctuation only)")
    return normalized
