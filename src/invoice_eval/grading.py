"""Compare a model answer with ground truth."""
from __future__ import annotations

import re

from .questions import AnswerType

NUMBER_TOLERANCE = 0.01
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def parse_number(text: str) -> float | None:
    """Parse '₹1,250.00', 'Rs. 1250', '1,00,000.50' style answers; first number wins."""
    # Commas are digit-group separators, including Indian lakh grouping (1,00,000.50).
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text.replace("₹", " "))
    match = _NUMBER_RE.search(cleaned)
    return float(match.group()) if match else None


def normalise_text(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", text).lower().split())


def is_correct(expected: str, got: str, answer_type: AnswerType) -> bool:
    if answer_type is AnswerType.NUMBER:
        e, g = parse_number(expected), parse_number(got)
        return e is not None and g is not None and abs(e - g) <= NUMBER_TOLERANCE
    if answer_type is AnswerType.YES_NO:
        words = normalise_text(got).split()
        return bool(words) and words[0] == normalise_text(expected)
    if answer_type is AnswerType.TEXT:
        return normalise_text(expected) == normalise_text(got)
    raise ValueError(f"Unsupported answer type: {answer_type!r}")
