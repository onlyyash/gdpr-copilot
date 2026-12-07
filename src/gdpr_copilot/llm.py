"""Structured LLM calls with token usage and cost tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from gdpr_copilot.config import Settings, cost_usd

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class Usage:
    step: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class StructuredLLM(Protocol):
    """Anything that can turn a prompt into a validated Pydantic object."""

    model_name: str

    def call(self, schema: type[T], system: str, user: str, step: str) -> tuple[T, Usage]: ...


class GeminiLLM:
    """LangChain chat model with structured output, fallbacks and usage tracking."""

    def __init__(self, model_name: str, settings: Settings, fallbacks: list[str] | None = None):
        self.model_name = model_name
        self.settings = settings
        self.fallbacks = [m for m in (fallbacks or []) if m != model_name]

    def _chat(self, name: str) -> Any:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from pydantic import SecretStr

        return ChatGoogleGenerativeAI(
            model=name,
            google_api_key=SecretStr(self.settings.google_api_key),
            max_retries=1,
            timeout=self.settings.llm_timeout_s,
        )

    def call(self, schema: type[T], system: str, user: str, step: str) -> tuple[T, Usage]:
        messages = [("system", system), ("human", user)]
        last_error: Exception | None = None
        for name in [self.model_name, *self.fallbacks]:
            try:
                runnable = self._chat(name).with_structured_output(schema, include_raw=True)
                out = runnable.invoke(messages)
            except Exception as exc:  # provider overloaded / unavailable -> try next model
                last_error = exc
                continue
            if out.get("parsing_error") or out.get("parsed") is None:
                last_error = ValueError(f"could not parse {schema.__name__}: {out.get('parsing_error')}")
                continue
            meta = getattr(out["raw"], "usage_metadata", None) or {}
            tin, tout = int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0))
            usage = Usage(step, name, tin, tout, cost_usd(name, tin, tout))
            return out["parsed"], usage
        raise RuntimeError(f"all models failed for step '{step}': {last_error}") from last_error
