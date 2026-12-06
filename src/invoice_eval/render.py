"""Render an Invoice as a clean PNG with Pillow."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .generator import Invoice

WIDTH, HEIGHT = 1000, 1400
MARGIN = 60
RUPEE = "\u20b9"

_ASSETS = Path(__file__).parent / "assets"
_FALLBACKS = (
    "/usr/share/fonts/truetype/dejavu/{name}",
    "/Library/Fonts/{name}",
    "C:/Windows/Fonts/{name}",
)


def find_font(bold: bool = False) -> Path:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidates = [_ASSETS / name] + [Path(p.format(name=name)) for p in _FALLBACKS]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No rupee-capable font found. Put {name} in {_ASSETS} (searched: {candidates})"
    )


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(find_font(bold)), size)


def _fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int, size: int, bold: bool):
    while size > 14:
        font = _font(size, bold)
        if draw.textlength(text, font=font) <= max_width:
            return font
        size -= 2
    return _font(14, bold)


def format_inr(value: float) -> str:
    return f"{RUPEE}{value:,.2f}"


def render_invoice(invoice: Invoice, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (WIDTH, HEIGHT), "white")
    d = ImageDraw.Draw(img)
    right = WIDTH - MARGIN
    inner = WIDTH - 2 * MARGIN

    d.text((MARGIN, 50), "TAX INVOICE", font=_font(22, True), fill="#555555")
    d.text((MARGIN, 90), invoice.vendor_name,
           font=_fit_font(d, invoice.vendor_name, inner, 40, True), fill="black")
    d.text((MARGIN, 150), f"GSTIN: {invoice.vendor_gstin}", font=_font(26), fill="black")
    d.text((MARGIN, 210), f"Invoice No: {invoice.invoice_no}", font=_font(26), fill="black")
    d.text((MARGIN, 250), f"Date: {invoice.date}", font=_font(26), fill="black")
    d.text((MARGIN, 310), f"Bill To: {invoice.buyer_name}",
           font=_fit_font(d, f"Bill To: {invoice.buyer_name}", inner, 26, False), fill="black")

    # Table: columns are right edges for numeric cells.
    col_qty, col_rate, col_amt = 560, 740, right
    y = 390
    d.line((MARGIN, y, right, y), fill="black", width=2)
    head = _font(24, True)
    d.text((MARGIN + 8, y + 12), "Item", font=head, fill="black")
    for x, label in ((col_qty, "Qty"), (col_rate, "Rate"), (col_amt, "Amount")):
        d.text((x, y + 12), label, font=head, fill="black", anchor="ra")
    y += 56
    d.line((MARGIN, y, right, y), fill="black", width=2)

    body = _font(24)
    for item in invoice.line_items:
        y += 14
        d.text((MARGIN + 8, y), item.name, font=body, fill="black")
        d.text((col_qty, y), str(item.qty), font=body, fill="black", anchor="ra")
        d.text((col_rate, y), format_inr(item.unit_price), font=body, fill="black", anchor="ra")
        d.text((col_amt, y), format_inr(item.amount), font=body, fill="black", anchor="ra")
        y += 46
        d.line((MARGIN, y, right, y), fill="#cccccc", width=1)

    y += 30
    for label, value, bold in (
        ("Subtotal", invoice.subtotal, False),
        ("CGST", invoice.cgst, False),
        ("SGST", invoice.sgst, False),
        ("Total", invoice.total, True),
    ):
        font = _font(28 if bold else 26, bold)
        d.text((col_rate, y), label, font=font, fill="black", anchor="ra")
        d.text((col_amt, y), format_inr(value), font=font, fill="black", anchor="ra")
        y += 50

    img.save(path)
    return path
