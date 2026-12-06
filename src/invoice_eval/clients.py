"""Model clients. The agent depends only on the ModelClient protocol."""
from __future__ import annotations

import base64
import json
import urllib.request
from pathlib import Path
from typing import Protocol


class ModelClient(Protocol):
    name: str

    def answer(self, image_path: Path, prompt: str) -> str: ...


class MockClient:
    """Returns ground truth. For tests and pipeline checks only."""

    name = "mock"

    def __init__(self, answers: dict[tuple[str, str], str]):
        self._answers = answers

    def answer(self, image_path: Path, prompt: str) -> str:
        return self._answers[(str(image_path), prompt)]


class OllamaClient:
    """Local vision model over HTTP (default qwen2.5vl at localhost:11434)."""

    def __init__(self, model: str = "qwen2.5vl", host: str = "http://localhost:11434",
                 timeout: float = 120.0):
        self.name = f"ollama:{model}"
        self._model, self._host, self._timeout = model, host.rstrip("/"), timeout

    def answer(self, image_path: Path, prompt: str) -> str:
        payload = {
            "model": self._model,
            "prompt": prompt,
            "images": [base64.b64encode(Path(image_path).read_bytes()).decode()],
            "stream": False,
        }
        req = urllib.request.Request(
            f"{self._host}/api/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            return json.loads(resp.read())["response"].strip()
