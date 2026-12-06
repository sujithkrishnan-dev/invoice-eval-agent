"""Dataset verifier. Every check returns a reason string when it fails, else None.

Checks per item:
  integrity      the degraded image on disk is the one the manifest recorded (sha256)
  expected       expected answer equals the answer recomputed from the invoice JSON
  unambiguous    the question has exactly one right answer for this invoice
  clean_ocr      OCR of the CLEAN image finds the key fields of the invoice JSON
  readable       at severity 3, OCR of the degraded image still finds the vendor name
Items failing only "readable" are marked ambiguous and dropped.
"""
from __future__ import annotations

import functools
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .build import sha256_file
from .generator import Invoice
from .questions import QUESTIONS_BY_ID

READABILITY_SEVERITY = 3


@functools.lru_cache(maxsize=512)
def _ocr_cached(path: str, mtime_ns: int) -> str:
    try:
        proc = subprocess.run(["tesseract", path, "stdout", "--psm", "6"],
                              capture_output=True, text=True, timeout=120, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError("tesseract is not installed (apt install tesseract-ocr)") from exc
    return proc.stdout


def ocr_text(path: Path) -> str:
    return _ocr_cached(str(path), path.stat().st_mtime_ns)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _money(value: float) -> str:
    return f"{value:,.2f}"


def _resolve(root: Path, rel: str) -> Path:
    return root / rel


def check_integrity(row: dict, root: Path) -> str | None:
    path = _resolve(root, row["image"])
    if not path.exists():
        return "integrity: degraded image missing"
    if sha256_file(path) != row["image_sha256"]:
        return "integrity: degraded image does not match recorded hash"
    return None


def _load_invoice(row: dict, root: Path) -> Invoice:
    return Invoice.model_validate_json(_resolve(root, row["invoice_json"]).read_text())


def check_expected(row: dict, root: Path) -> str | None:
    question = QUESTIONS_BY_ID.get(row["question_id"])
    if question is None:
        return f"expected: unknown question id {row['question_id']}"
    recomputed = question.expected_answer(_load_invoice(row, root))
    if recomputed != row["expected"]:
        return f"expected: manifest says {row['expected']!r}, invoice data says {recomputed!r}"
    return None


def check_unambiguous(row: dict, root: Path) -> str | None:
    question = QUESTIONS_BY_ID[row["question_id"]]
    if not row["expected"].strip():
        return "unambiguous: empty expected answer"
    if not question.is_unambiguous(_load_invoice(row, root)):
        return "unambiguous: more than one valid answer"
    return None


def check_clean_ocr(row: dict, root: Path) -> str | None:
    inv = _load_invoice(row, root)
    text = _squash(ocr_text(_resolve(root, row["clean_image"])))
    fields = {
        "vendor_name": inv.vendor_name, "invoice_no": inv.invoice_no, "date": inv.date,
        "subtotal": _money(inv.subtotal), "total": _money(inv.total),
    }
    missing = [name for name, value in fields.items() if _squash(value) not in text]
    if missing:
        return f"clean_ocr: image text does not match JSON for {', '.join(missing)}"
    return None


def check_readable(row: dict, root: Path) -> str | None:
    if row["severity"] < READABILITY_SEVERITY:
        return None
    vendor = _load_invoice(row, root).vendor_name
    if _squash(vendor) not in _squash(ocr_text(_resolve(root, row["image"]))):
        return "ambiguous: vendor name not readable at severity 3"
    return None


CHECKS = (check_integrity, check_expected, check_unambiguous, check_clean_ocr, check_readable)


@dataclass
class Outcome:
    reasons: list[str] = field(default_factory=list)

    @property
    def kept(self) -> bool:
        return not self.reasons


def verify_item(row: dict, root: Path) -> Outcome:
    outcome = Outcome()
    for check in CHECKS:
        try:
            reason = check(row, root)
        except (OSError, ValueError, KeyError) as exc:  # missing file, bad JSON, bad row
            reason = f"{check.__name__.removeprefix('check_')}: {type(exc).__name__}: {exc}"
        if reason:
            outcome.reasons.append(reason)
    return outcome


def verify_dataset(rows: list[dict], root: Path) -> list[Outcome]:
    return [verify_item(row, root) for row in rows]
