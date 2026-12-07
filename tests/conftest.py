from __future__ import annotations

from collections import deque
from typing import Any

import pytest

from gdpr_copilot.ingest import Chunk
from gdpr_copilot.llm import Usage
from gdpr_copilot.retriever import Hit

CHUNKS = [
    Chunk("art17-0", 17, "Right to erasure", "The data subject shall have the right to erasure."),
    Chunk("art33-0", 33, "Notification of a personal data breach", "Notify within 72 hours."),
    Chunk("art37-0", 37, "Designation of the data protection officer", "Designate a DPO where..."),
]


class FakeRetriever:
    def __init__(self, hits: list[Hit] | None = None) -> None:
        self.hits = hits if hits is not None else [Hit(c, 1.0) for c in CHUNKS]
        self.queries: list[str] = []

    def search(self, query: str, k: int) -> list[Hit]:
        self.queries.append(query)
        return self.hits[:k]


class ScriptedLLM:
    """Returns pre-scripted structured outputs in order, recording each call."""

    def __init__(self, *outputs: Any, model_name: str = "fake-model") -> None:
        self.outputs = deque(outputs)
        self.model_name = model_name
        self.calls: list[tuple[str, str]] = []

    def call(self, schema: Any, system: str, user: str, step: str) -> tuple[Any, Usage]:
        self.calls.append((step, user))
        out = self.outputs.popleft()
        assert isinstance(out, schema), f"step {step} expected {schema.__name__}"
        return out, Usage(step, self.model_name, 100, 20, 0.0001)


@pytest.fixture
def retriever() -> FakeRetriever:
    return FakeRetriever()
