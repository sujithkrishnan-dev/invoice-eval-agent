import pytest

from invoice_eval.generator import generate_invoice

SEEDS = range(50)


@pytest.mark.parametrize("seed", SEEDS)
def test_totals_add_up(seed):
    inv = generate_invoice(seed)
    assert 2 <= len(inv.line_items) <= 6
    for item in inv.line_items:
        assert item.amount == pytest.approx(item.qty * item.unit_price, abs=0.005)
    assert inv.subtotal == pytest.approx(sum(i.amount for i in inv.line_items), abs=0.005)
    assert inv.cgst == inv.sgst
    assert inv.total == pytest.approx(inv.subtotal + inv.cgst + inv.sgst, abs=0.005)
    rate = (inv.cgst + inv.sgst) / inv.subtotal * 100
    assert any(rate == pytest.approx(r, abs=0.1) for r in (5, 12, 18))


def test_same_seed_same_invoice():
    assert generate_invoice(7) == generate_invoice(7)
    assert generate_invoice(7) != generate_invoice(8)


@pytest.mark.parametrize("seed", SEEDS)
def test_gstin_has_15_characters(seed):
    assert len(generate_invoice(seed).vendor_gstin) == 15


def test_date_format_and_currency():
    inv = generate_invoice(3)
    d, m, y = inv.date.split("/")
    assert (len(d), len(m), len(y)) == (2, 2, 4)
    assert inv.currency == "INR"
