import pytest

from invoice_eval.generator import generate_invoice
from invoice_eval.questions import QUESTIONS, QUESTIONS_BY_ID, AnswerType, build_prompt


def test_six_templates():
    assert [q.question_id for q in QUESTIONS] == [
        "total", "gst", "vendor", "date", "top_item", "totals_match"]


@pytest.mark.parametrize("seed", range(20))
def test_expected_answers_come_from_invoice_data(seed):
    inv = generate_invoice(seed)
    answers = {q.question_id: q.instantiate(inv) for q in QUESTIONS}
    assert answers["total"][1] == f"{inv.total:.2f}"
    assert answers["gst"][1] == f"{inv.cgst + inv.sgst:.2f}"
    assert answers["vendor"][1] == inv.vendor_name
    assert answers["date"][1] == inv.date
    assert answers["top_item"][1] == max(inv.line_items, key=lambda i: i.amount).name
    assert answers["totals_match"][1] == "yes"


@pytest.mark.parametrize("seed", range(20))
def test_mismatch_invoice_answers_no(seed):
    inv = generate_invoice(seed, mismatch=True)
    assert round(inv.subtotal + inv.cgst + inv.sgst, 2) != inv.total
    assert QUESTIONS_BY_ID["totals_match"].instantiate(inv)[1] == "no"


def test_each_template_returns_text_answer_and_type():
    inv = generate_invoice(1)
    for q in QUESTIONS:
        text, expected, answer_type = q.instantiate(inv)
        assert text and expected and isinstance(answer_type, AnswerType)
        assert build_prompt(q).startswith(text)


def test_mismatch_does_not_change_default_invoice():
    assert generate_invoice(5) == generate_invoice(5, mismatch=False)
