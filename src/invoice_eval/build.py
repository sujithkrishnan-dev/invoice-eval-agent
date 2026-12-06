"""Build the eval dataset: python -m invoice_eval.build --n 50 --seed 7

Items cycle through every (family, level) combination and every question, so the
set is balanced. Each item has its own invoice. Ground truth comes from the invoice
JSON, never from the image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .degrade import ALL_DISTORTIONS, apply_distortion
from .generator import generate_invoice
from .questions import QUESTIONS, build_prompt
from .render import render_invoice

MANIFEST = "manifest.jsonl"
DROPPED = "dropped.jsonl"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_dataset(n: int, root: Path, seed: int = 7) -> list[dict]:
    """Write images + invoice JSON under root and return manifest rows (all items)."""
    rows = []
    for i in range(n):
        item_id = f"item_{i:04d}"
        item_seed = seed * 10_000 + i
        # Walk the (question x distortion) grid so every pair appears once per 54 items.
        distortion = ALL_DISTORTIONS[i % len(ALL_DISTORTIONS)]
        question = QUESTIONS[(i // len(ALL_DISTORTIONS)) % len(QUESTIONS)]
        # About half of the yes/no items get a deliberately wrong printed total.
        mismatch = question.question_id == "totals_match" and (i % len(ALL_DISTORTIONS)) % 2 == 1
        invoice = generate_invoice(item_seed, mismatch=mismatch)

        clean = render_invoice(invoice, root / "clean" / f"{item_id}.png")
        json_path = root / "json" / f"{item_id}.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(invoice.model_dump_json(indent=2))
        degraded = root / "degraded" / f"{item_id}.png"
        params = apply_distortion(clean, degraded, distortion, item_seed)

        _, expected, answer_type = question.instantiate(invoice)
        rows.append({
            "item_id": item_id,
            "seed": item_seed,
            "image": str(degraded.relative_to(root)),
            "image_sha256": sha256_file(degraded),
            "clean_image": str(clean.relative_to(root)),
            "invoice_json": str(json_path.relative_to(root)),
            "question_id": question.question_id,
            "question": build_prompt(question),
            "answer_type": answer_type.value,
            "expected": expected,
            "distortion": distortion.family,
            "severity": distortion.level,
            "params": params,
        })
    write_jsonl(root / MANIFEST, rows)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> None:
    from .verifier import verify_dataset  # local import: verifier needs tesseract

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("data/items"))
    args = parser.parse_args(argv)

    rows = build_dataset(args.n, args.out, args.seed)
    outcomes = verify_dataset(rows, args.out)
    kept = [r for r, o in zip(rows, outcomes) if o.kept]
    dropped = [{**r, "drop_reasons": o.reasons} for r, o in zip(rows, outcomes) if not o.kept]
    write_jsonl(args.out / MANIFEST, kept)
    write_jsonl(args.out / DROPPED, dropped)

    print(f"Built {len(rows)} items: kept {len(kept)}, dropped {len(dropped)}")
    reasons = Counter(reason.split(":")[0] for d in dropped for reason in d["drop_reasons"])
    for reason, count in reasons.most_common():
        print(f"  dropped for {reason}: {count}")
    print("Kept by distortion:", dict(Counter(f"{r['distortion']}:{r['severity']}" for r in kept)))
    print("Kept by question:", dict(Counter(r["question_id"] for r in kept)))


if __name__ == "__main__":
    main()
