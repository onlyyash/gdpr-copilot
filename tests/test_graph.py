from gdpr_copilot.graph import NO_CONTEXT_REPLY, OFF_TOPIC_REPLY, Answer, Grades, Rewrite, Route, build_graph

from .conftest import FakeRetriever, ScriptedLLM


def test_happy_path_answers_with_citations(retriever: FakeRetriever) -> None:
    router = ScriptedLLM(Route(category="gdpr"))
    grader = ScriptedLLM(Grades(relevant_ids=["art33-0"]))
    answerer = ScriptedLLM(Answer(answer="Within 72 hours.", cited_articles=[33]))
    res = build_graph(retriever, router, grader, answerer).invoke({"question": "breach deadline?"})
    assert res["answer"] == "Within 72 hours."
    assert res["citations"] == [33]
    assert res["trace"] == ["route", "retrieve", "grade", "generate", "verify"]
    assert [u["step"] for u in res["usage"]] == ["route", "grade", "generate"]
    # only the graded-relevant passage reaches the answer model
    assert "art33-0" in answerer.calls[0][1] and "art17-0" not in answerer.calls[0][1]


def test_off_topic_is_refused_without_retrieval(retriever: FakeRetriever) -> None:
    router = ScriptedLLM(Route(category="off_topic"))
    res = build_graph(retriever, router, ScriptedLLM(), ScriptedLLM()).invoke(
        {"question": "capital of France?"}
    )
    assert res["answer"] == OFF_TOPIC_REPLY
    assert res["trace"] == ["route", "refuse"]
    assert retriever.queries == []


def test_no_relevant_passages_triggers_rewrite_then_retry(retriever: FakeRetriever) -> None:
    router = ScriptedLLM(Route(category="gdpr"))
    grader = ScriptedLLM(
        Grades(relevant_ids=[]),
        Rewrite(query="right to erasure controller"),
        Grades(relevant_ids=["art17-0"]),
    )
    answerer = ScriptedLLM(Answer(answer="Yes, under Article 17.", cited_articles=[17]))
    res = build_graph(retriever, router, grader, answerer).invoke({"question": "can they wipe me?"})
    assert retriever.queries == ["can they wipe me?", "right to erasure controller"]
    assert res["trace"] == [
        "route",
        "retrieve",
        "grade",
        "rewrite",
        "retrieve",
        "grade",
        "generate",
        "verify",
    ]
    assert res["citations"] == [17]


def test_gives_up_after_max_rewrites(retriever: FakeRetriever) -> None:
    router = ScriptedLLM(Route(category="gdpr"))
    grader = ScriptedLLM(Grades(relevant_ids=[]), Rewrite(query="x"), Grades(relevant_ids=[]))
    res = build_graph(retriever, router, grader, ScriptedLLM(), max_rewrites=1).invoke({"question": "??"})
    assert res["answer"] == NO_CONTEXT_REPLY
    assert res["trace"][-1] == "no_context"


def test_invalid_citation_triggers_regeneration(retriever: FakeRetriever) -> None:
    router = ScriptedLLM(Route(category="gdpr"))
    grader = ScriptedLLM(Grades(relevant_ids=["art33-0"]))
    answerer = ScriptedLLM(
        Answer(answer="See Article 99.", cited_articles=[33, 99]),
        Answer(answer="See Article 33.", cited_articles=[33]),
    )
    res = build_graph(retriever, router, grader, answerer).invoke({"question": "breach?"})
    assert res["answer"] == "See Article 33."
    assert res["citations"] == [33]
    assert res["trace"].count("generate") == 2
    assert "Article(s) [99]" in answerer.calls[1][1]


def test_hallucinated_citations_are_dropped_after_retry_budget(retriever: FakeRetriever) -> None:
    router = ScriptedLLM(Route(category="gdpr"))
    grader = ScriptedLLM(Grades(relevant_ids=["art33-0"]))
    bad = Answer(answer="x", cited_articles=[33, 99])
    answerer = ScriptedLLM(bad, bad)
    res = build_graph(retriever, router, grader, answerer, max_regenerations=1).invoke({"question": "q"})
    assert res["citations"] == [33]


def test_naive_mode_skips_grading_and_verification(retriever: FakeRetriever) -> None:
    router = ScriptedLLM(Route(category="gdpr"))
    answerer = ScriptedLLM(Answer(answer="ok", cited_articles=[17, 33]))
    res = build_graph(retriever, router, ScriptedLLM(), answerer, agentic=False).invoke({"question": "q"})
    assert res["trace"] == ["route", "retrieve", "accept_all", "generate"]
    assert res["citations"] == [17, 33]
