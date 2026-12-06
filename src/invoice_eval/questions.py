"""Question templates. Expected answers are derived from Invoice data only."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from .generator import Invoice


class AnswerType(str, Enum):
    NUMBER = "number"
    TEXT = "text"
    YES_NO = "yes_no"


@dataclass(frozen=True)
class Question:
    question_id: str
    text: str
    answer_type: AnswerType
    expected_answer: Callable[[Invoice], str]
    is_unambiguous: Callable[[Invoice], bool] = lambda inv: True

    def instantiate(self, invoice: Invoice) -> tuple[str, str, AnswerType]:
        """(question_text, expected_answer, answer_type) for this invoice."""
        return self.text, self.expected_answer(invoice), self.answer_type


def _amount(value: float) -> str:
    return f"{value:.2f}"


def _top_items(inv: Invoice):
    top = max(i.amount for i in inv.line_items)
    return [i for i in inv.line_items if i.amount == top]


def _totals_match(inv: Invoice) -> bool:
    return round(inv.subtotal + inv.cgst + inv.sgst, 2) == round(inv.total, 2)


QUESTIONS: tuple[Question, ...] = (
    Question("total", "What is the total amount payable, in rupees?", AnswerType.NUMBER,
             lambda inv: _amount(inv.total)),
    Question("gst", "What is the total GST amount (CGST plus SGST), in rupees?", AnswerType.NUMBER,
             lambda inv: _amount(round(inv.cgst + inv.sgst, 2))),
    Question("vendor", "What is the vendor name on this invoice?", AnswerType.TEXT,
             lambda inv: inv.vendor_name),
    Question("date", "What is the invoice date, in DD/MM/YYYY format?", AnswerType.TEXT,
             lambda inv: inv.date),
    Question("top_item", "Which line item has the highest amount? Give the item name.",
             AnswerType.TEXT, lambda inv: _top_items(inv)[0].name,
             lambda inv: len(_top_items(inv)) == 1),
    Question("totals_match",
             "Does the subtotal plus CGST plus SGST equal the total? Answer yes or no.",
             AnswerType.YES_NO, lambda inv: "yes" if _totals_match(inv) else "no"),
)

QUESTIONS_BY_ID = {q.question_id: q for q in QUESTIONS}

_HINTS = {
    AnswerType.NUMBER: "Answer with a number only, no explanation.",
    AnswerType.TEXT: "Answer with the text only, no explanation.",
    AnswerType.YES_NO: "Answer with yes or no only.",
}


def build_prompt(question: Question) -> str:
    hint = _HINTS[question.answer_type]
    if question.answer_type is AnswerType.YES_NO:
        return question.text  # the question already says how to answer
    return f"{question.text} {hint}"
