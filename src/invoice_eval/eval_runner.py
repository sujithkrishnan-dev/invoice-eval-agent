"""Eval runner: build items -> ask a model one question per image -> grade. Not an agent."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .build import build_dataset, read_jsonl, MANIFEST
from .clients import MockClient, ModelClient, OllamaClient
from .grading import is_correct
from .questions import AnswerType


@dataclass(frozen=True)
class Item:
    item_id: str
    image_path: Path
    distortion: str
    severity: int
    question_id: str
    prompt: str
    expected: str
    answer_type: AnswerType

    @classmethod
    def from_manifest_row(cls, row: dict, root: Path) -> "Item":
        return cls(row["item_id"], root / row["image"], row["distortion"], row["severity"],
                   row["question_id"], row["question"], row["expected"],
                   AnswerType(row["answer_type"]))


@dataclass(frozen=True)
class Result:
    item_id: str
    distortion: str
    severity: int
    question: str
    expected: str
    got: str
    correct: bool


def load_items(manifest: Path) -> list[Item]:
    return [Item.from_manifest_row(row, manifest.parent) for row in read_jsonl(manifest)]


def grade_items(items: list[Item], client: ModelClient) -> list[Result]:
    results = []
    for item in items:
        got = client.answer(item.image_path, item.prompt)
        results.append(Result(item.item_id, item.distortion, item.severity, item.question_id,
                              item.expected, got, is_correct(item.expected, got, item.answer_type)))
    return results


def write_results(results: list[Result], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"run_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    path.write_text("".join(json.dumps(asdict(r)) + "\n" for r in results))
    return path


def make_client(name: str, items: list[Item], model: str) -> ModelClient:
    if name == "mock":
        return MockClient({(str(i.image_path), i.prompt): i.expected for i in items})
    if name == "ollama":
        return OllamaClient(model=model)
    raise ValueError(f"Unknown client: {name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", choices=("mock", "ollama"), default="mock")
    parser.add_argument("--model", default="qwen2.5vl")
    parser.add_argument("--manifest", type=Path, help=f"run on a built dataset ({MANIFEST})")
    parser.add_argument("--n", type=int, default=5, help="items to build when no manifest given")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path, default=Path("data/agent"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    if args.manifest is None:
        build_dataset(args.n, args.data, args.seed)
        args.manifest = args.data / MANIFEST
    items = load_items(args.manifest)
    results = grade_items(items, make_client(args.client, items, args.model))
    for r in results:
        print(f"{r.item_id} {r.distortion}:{r.severity} {r.question:<12} "
              f"expected={r.expected!r} got={r.got!r} correct={r.correct}")
    path = write_results(results, args.results)
    print(f"{sum(r.correct for r in results)}/{len(results)} correct -> {path}")


if __name__ == "__main__":
    main()
