import json

import pytest

from invoice_eval.eval_runner import grade_items, load_items, main, make_client, write_results
from invoice_eval.build import MANIFEST, build_dataset
from invoice_eval.grading import is_correct, parse_number
from invoice_eval.questions import AnswerType


@pytest.fixture
def items(tmp_path):
    build_dataset(18, tmp_path, seed=1)
    return load_items(tmp_path / MANIFEST)


def test_mock_client_scores_100_percent(items):
    results = grade_items(items, make_client("mock", items, ""))
    assert len(results) == 18 and all(r.correct for r in results)
    assert all(i.image_path.exists() for i in items)


def test_wrong_answers_are_marked_incorrect(items):
    class Wrong:
        name = "wrong"

        def answer(self, image_path, prompt):
            return "nonsense 0"

    assert not any(r.correct for r in grade_items(items, Wrong()))


def test_results_jsonl_written(items, tmp_path):
    results = grade_items(items[:3], make_client("mock", items, ""))
    rows = [json.loads(line) for line in write_results(results, tmp_path / "r").read_text().splitlines()]
    assert len(rows) == 3
    assert set(rows[0]) == {"item_id", "distortion", "severity", "question", "expected", "got", "correct"}


def test_cli_mock(tmp_path, capsys):
    main(["--client", "mock", "--n", "5", "--data", str(tmp_path / "d"), "--results", str(tmp_path / "r")])
    assert "5/5 correct" in capsys.readouterr().out
    assert len(list((tmp_path / "r").glob("run_*.jsonl"))) == 1


@pytest.mark.parametrize("text,value", [
    ("1,250.00", 1250.0), ("₹1,250.00", 1250.0), ("Rs. 1250", 1250.0),
    ("₹ 11,382.72", 11382.72), ("The total is ₹2,555.92.", 2555.92),
    ("1250", 1250.0), ("1,00,000.50", 100000.5),
])
def test_parse_number(text, value):
    assert parse_number(text) == value


def test_grading_rules():
    assert is_correct("1250.00", "₹1,250.00", AnswerType.NUMBER)
    assert is_correct("1250.00", "1250.009", AnswerType.NUMBER)
    assert not is_correct("1250.00", "1250.05", AnswerType.NUMBER)
    assert is_correct("Bhatnagar LLC", "  bhatnagar,  llc. ", AnswerType.TEXT)
    assert not is_correct("Bhatnagar LLC", "Bhatnagar Ltd", AnswerType.TEXT)
    assert is_correct("yes", "Yes, they match.", AnswerType.YES_NO)
    assert not is_correct("no", "Yes", AnswerType.YES_NO)
    assert not is_correct("yes", "", AnswerType.YES_NO)
