"""Synthetic Indian GST tax invoice generator.

Every number is computed in code, so ground truth is correct by construction.
"""
from __future__ import annotations

import random
import string
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from faker import Faker
from pydantic import BaseModel

GST_RATES = (5, 12, 18)
CENT = Decimal("0.01")

# Valid GST state codes (a representative subset).
STATE_CODES = ("07", "19", "24", "27", "29", "32", "33", "36")

SHOP_ITEMS = (
    "Basmati Rice 5kg", "Toor Dal 1kg", "Sunflower Oil 1L", "Tea Powder 500g",
    "Notebook A4", "Ball Pen Pack", "Steel Tiffin Box", "LED Bulb 9W",
    "Cotton Towel", "Bath Soap Pack", "Mixer Jar", "Phone Charger",
    "School Bag", "Water Bottle 1L", "Detergent 2kg", "Wall Clock",
)


class LineItem(BaseModel):
    name: str
    qty: int
    unit_price: float
    amount: float


class Invoice(BaseModel):
    invoice_no: str
    date: str  # DD/MM/YYYY
    vendor_name: str
    vendor_gstin: str
    buyer_name: str
    line_items: list[LineItem]
    subtotal: float
    cgst: float
    sgst: float
    total: float
    currency: str = "INR"


def _money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def _make_gstin(rng: random.Random) -> str:
    """15 characters: state(2) + PAN(10) + entity(1) + 'Z' + checksum(1)."""
    pan = (
        "".join(rng.choices(string.ascii_uppercase, k=5))
        + "".join(rng.choices(string.digits, k=4))
        + rng.choice(string.ascii_uppercase)
    )
    entity = rng.choice(string.digits[1:])
    check = rng.choice(string.digits + string.ascii_uppercase)
    return f"{rng.choice(STATE_CODES)}{pan}{entity}Z{check}"


def _make_line_items(rng: random.Random) -> list[LineItem]:
    items = []
    for name in rng.sample(SHOP_ITEMS, k=rng.randint(2, 6)):
        qty = rng.randint(1, 5)
        unit_price = Decimal(rng.randint(2000, 120000)) / 100
        items.append(
            LineItem(
                name=name,
                qty=qty,
                unit_price=float(unit_price),
                amount=float(_money(unit_price * qty)),
            )
        )
    return items


def generate_invoice(seed: int, mismatch: bool = False) -> Invoice:
    """mismatch=True prints a total that differs from subtotal + tax (for the yes/no question)."""
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)

    line_items = _make_line_items(rng)
    subtotal = _money(sum(Decimal(str(i.amount)) for i in line_items))
    rate = rng.choice(GST_RATES)
    half_tax = _money(subtotal * rate / 100 / 2)
    total = _money(subtotal + half_tax + half_tax)

    if mismatch:
        delta = Decimal(rng.randint(1, 50)) * rng.choice((-1, 1))
        total = _money(total + delta)

    invoice_date = date(2025, 4, 1) + timedelta(days=rng.randint(0, 364))
    return Invoice(
        invoice_no=f"INV-{rng.randint(100000, 999999)}",
        date=invoice_date.strftime("%d/%m/%Y"),
        vendor_name=fake.company(),
        vendor_gstin=_make_gstin(rng),
        buyer_name=fake.name(),
        line_items=line_items,
        subtotal=float(subtotal),
        cgst=float(half_tax),
        sgst=float(half_tax),
        total=float(total),
    )
