"""Mutation test: corrupt a verified dataset on purpose, check the verifier notices.

Prints a table (mutation type, count, caught, missed) and saves it to
results/mutation_table.md for the write-ups.
"""
import json
from pathlib import Path

import pytest

from invoice_eval.build import build_dataset
from invoice_eval.verifier import verify_item

CATCH_RATE_FLOOR = 0.95


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("mutation")
    rows = build_dataset(54, root, seed=7)  # 54 = the full question x distortion grid
    kept = [r for r in rows if verify_item(r, root).kept]
    assert len(kept) >= 45, "baseline dataset must verify before mutating it"
    return root, kept


def _edited_json(root: Path, row: dict, **changes) -> str:
    data = json.loads((root / row["invoice_json"]).read_text())
    data.update(changes)
    rel = Path("mutated") / f"{row['item_id']}_{'_'.join(changes)}.json"
    (root / rel).parent.mkdir(exist_ok=True)
    (root / rel).write_text(json.dumps(data))
    return str(rel)


def _vendor(root: Path, row: dict) -> str:
    return json.loads((root / row["invoice_json"]).read_text())["vendor_name"]


def total_plus_1_rupee(root, row, other):
    total = json.loads((root / row["invoice_json"]).read_text())["total"]
    return {**row, "invoice_json": _edited_json(root, row, total=round(total + 1, 2))}


def swapped_vendor_name(root, row, other):
    return {**row, "invoice_json": _edited_json(root, row, vendor_name=_vendor(root, other))}


def expected_total_off_by_1(root, row, other):
    if row["question_id"] != "total":
        return None
    return {**row, "expected": f"{float(row['expected']) + 1:.2f}"}


def flipped_yes_no(root, row, other):
    if row["question_id"] != "totals_match":
        return None
    return {**row, "expected": "no" if row["expected"] == "yes" else "yes"}


def wrong_clean_image(root, row, other):
    return {**row, "clean_image": other["clean_image"]}


def wrong_degraded_image(root, row, other):
    return {**row, "image": other["image"]}


MUTATIONS = (total_plus_1_rupee, swapped_vendor_name, expected_total_off_by_1,
             flipped_yes_no, wrong_clean_image, wrong_degraded_image)


def test_verifier_catches_deliberate_corruption(dataset, capsys):
    root, rows = dataset
    table, total, caught_total = [], 0, 0
    for mutate in MUTATIONS:
        count = caught = 0
        for i, row in enumerate(rows):
            other = rows[(i + 1) % len(rows)]
            mutated = mutate(root, row, other)
            if mutated is None:
                continue
            count += 1
            caught += not verify_item(mutated, root).kept
        table.append((mutate.__name__, count, caught, count - caught))
        total += count
        caught_total += caught

    lines = ["| mutation | count | caught | missed |", "|---|---|---|---|"]
    lines += [f"| {n} | {c} | {k} | {m} |" for n, c, k, m in table]
    lines.append(f"| **all** | {total} | {caught_total} | {total - caught_total} |")
    report = "\n".join(lines) + f"\n\nCatch rate: {caught_total / total:.1%}\n"
    Path("results").mkdir(exist_ok=True)
    Path("results/mutation_table.md").write_text(report)
    with capsys.disabled():
        print("\n" + report)

    assert caught_total / total >= CATCH_RATE_FLOOR
    for name, count, caught, _ in table:
        assert count > 0, f"{name} never applied"
        assert caught / count >= CATCH_RATE_FLOOR, f"{name} below the floor"
