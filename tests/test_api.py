from typing import Any

from fastapi.testclient import TestClient

from gdpr_copilot.api import RateLimiter, create_app
from gdpr_copilot.config import Settings


class FakeGraph:
    def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        return {
            "answer": "Within 72 hours.",
            "citations": [33],
            "route": "gdpr",
            "trace": ["route", "retrieve", "grade", "generate", "verify"],
            "usage": [
                {"step": "generate", "model": "m", "input_tokens": 10, "output_tokens": 5, "cost_usd": 0.001}
            ],
        }


class BrokenGraph:
    def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("provider down")


def client(graph: Any, **kw: Any) -> TestClient:
    settings = Settings(google_api_key="test", **kw)
    return TestClient(create_app(settings, graph=graph, titles={33: "Breach notification"}))


def test_ask_returns_answer_citations_and_cost() -> None:
    with client(FakeGraph()) as c:
        r = c.post("/ask", json={"question": "breach deadline?"})
    assert r.status_code == 200
    d = r.json()
    assert d["citations"][0]["article"] == 33 and d["citations"][0]["title"] == "Breach notification"
    assert d["total_cost_usd"] == 0.001 and d["steps"][-1] == "verify"


def test_validation_and_health() -> None:
    with client(FakeGraph()) as c:
        assert c.get("/health").json() == {"status": "ok"}
        assert c.post("/ask", json={"question": ""}).status_code == 422


def test_provider_failure_returns_502() -> None:
    with client(BrokenGraph()) as c:
        r = c.post("/ask", json={"question": "anything"})
    assert r.status_code == 502 and "RuntimeError" in r.json()["detail"]


def test_rate_limit() -> None:
    with client(FakeGraph(), rate_limit_requests=2) as c:
        codes = [c.post("/ask", json={"question": "abc"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_rate_limiter_window_expires() -> None:
    rl = RateLimiter(1, 0)
    assert rl.allow("a") and rl.allow("a")
