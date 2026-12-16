"""Fixed benign prompts and JSONL receipts shared by the C2-0 probes."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

PROMPT_LAYOUT = "qwen3-no-think-c20-v1"
_INSTRUCTIONS = (
    "<|im_start|>system\nAnswer the final inventory question with its answer only. "
    "The preceding weather notes are unrelated.\n"
)
_NOTE = " Clouds and gusts varied through the day. Rain was light before noon. Temperatures fell in the evening."
_CLOSE = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@dataclass(frozen=True)
class Case:
    name: str
    token_ids: tuple[int, ...]
    expected: str

    @property
    def prompt_sha256(self) -> str:
        data = json.dumps(self.token_ids, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(data).hexdigest()


def build_cases(encode: Callable[[str], Sequence[int]]) -> tuple[Case, ...]:
    """Return the same two tokenized tasks regardless of engine or cache arm."""
    start = tuple(encode(_INSTRUCTIONS))
    note = tuple(encode(_NOTE))
    if not note:
        raise ValueError("empty tokenizer output for the calibration filler")

    cases = []
    for name, size, query, answer in (
        ("inventory-word-256", 256, "The code word for crate A is MAPLE. What is the code word for crate A?", "MAPLE"),
        ("inventory-number-768", 768, "Shelf C contains 17 sealed boxes. How many sealed boxes does shelf C contain?", "17"),
    ):
        tail = tuple(encode(f"\n<|im_end|>\n<|im_start|>user\n{query}{_CLOSE}"))
        count = size - len(start) - len(tail)
        if count < 0:
            raise ValueError("fixed prompt cannot fit its requested token length")
        filler = (note * ((count + len(note) - 1) // len(note)))[:count]
        cases.append(Case(name, start + filler + tail, answer))
    return tuple(cases)


class Jsonl:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._stream = None

    def __enter__(self) -> Jsonl:
        self._stream = self.path.open("x", encoding="utf-8")
        return self

    def emit(self, event: str, **fields) -> None:
        if self._stream is None:
            raise RuntimeError("JSONL receipt is not open")
        self._stream.write(json.dumps({"event": event, **fields}, allow_nan=False, sort_keys=True) + "\n")
        self._stream.flush()

    def __exit__(self, *exc):
        self._stream.close()
        self._stream = None
