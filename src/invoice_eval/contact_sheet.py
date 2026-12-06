"""Render one invoice across all distortion families and levels, to check damage by eye.

python -m invoice_eval.contact_sheet --seed 3 --out data/contact_sheet.png
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .degrade import FAMILIES, LEVELS, Distortion, degrade_image
from .generator import generate_invoice
from .render import find_font, render_invoice

CELL_W, CELL_H, LABEL_H = 420, 560, 34


def build_contact_sheet(seed: int, out: Path) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        clean = Image.open(render_invoice(generate_invoice(seed), Path(tmp) / "clean.png")).convert("RGB")
    cols = ["clean", *[f"level {lvl}" for lvl in LEVELS]]
    sheet = Image.new("RGB", (CELL_W * len(cols), (CELL_H + LABEL_H) * len(FAMILIES)), "#dddddd")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(find_font(True)), 20)
    for row, family in enumerate(FAMILIES):
        for col, name in enumerate(cols):
            img = clean if col == 0 else degrade_image(clean, Distortion(family, col), seed)[0]
            x, y = col * CELL_W, row * (CELL_H + LABEL_H)
            draw.text((x + 8, y + 6), f"{family} - {name}", font=font, fill="black")
            sheet.paste(img.resize((CELL_W - 4, CELL_H - 4)), (x + 2, y + LABEL_H))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("data/contact_sheet.png"))
    args = parser.parse_args(argv)
    print(f"Wrote {build_contact_sheet(args.seed, args.out)}")


if __name__ == "__main__":
    main()
