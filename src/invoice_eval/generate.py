"""CLI: python -m invoice_eval.generate --n 10 --out data/clean"""
from __future__ import annotations

import argparse
from pathlib import Path

from .generator import generate_invoice
from .render import render_invoice


def generate_dataset(n: int, out: Path, first_seed: int = 1) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    images = []
    for i in range(1, n + 1):
        invoice = generate_invoice(first_seed + i - 1)
        stem = f"inv_{i:04d}"
        images.append(render_invoice(invoice, out / f"{stem}.png"))
        (out / f"{stem}.json").write_text(invoice.model_dump_json(indent=2))
    return images


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("data/clean"))
    args = parser.parse_args(argv)
    images = generate_dataset(args.n, args.out)
    print(f"Wrote {len(images)} invoices to {args.out}")


if __name__ == "__main__":
    main()
