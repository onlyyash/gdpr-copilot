"""LangGraph workflow: route -> retrieve -> grade -> (rewrite -> retrieve) -> answer -> verify."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from gdpr_copilot.llm import StructuredLLM
from gdpr_copilot.retriever import Hit, Retriever

OFF_TOPIC_REPLY = (
    "I can only answer questions about the GDPR (EU Regulation 2016/679). "
    "Try asking about consent, data subject rights, breaches, processors or fines."
)
NO_CONTEXT_REPLY = (
    "I could not find articles in the GDPR that answer this question. "
    "Try rephrasing it or naming the right or obligation you mean."
)


# ---------- structured outputs ----------
class Route(BaseModel):
    category: Literal["gdpr", "off_topic"] = Field(
        description="'gdpr' if the question is about data protection, privacy law or the GDPR"
    )


class Grades(BaseModel):
    relevant_ids: list[str] = Field(
        description="ids of the passages that help answer the question; empty if none do"
    )


class Rewrite(BaseModel):
    query: str = Field(description="a search query using the GDPR's own legal terms")


class Answer(BaseModel):
    answer: str = Field(description="a clear answer in plain English, 2-6 sentences")
    cited_articles: list[int] = Field(description="GDPR article numbers the answer relies on")


# ---------- state ----------
class State(TypedDict, total=False):
    question: str
    query: str
    route: str
    hits: list[Hit]
    relevant: list[Hit]
    rewrites: int
    regenerations: int
    feedback: str
    answer: str
    citations: list[int]
    invalid_citations: list[int]
    trace: list[str]
    usage: list[dict[str, Any]]


ROUTER_PROMPT = "You classify user questions for a GDPR legal assistant."
GRADER_PROMPT = (
    "You check retrieved passages of the GDPR. Return the ids of passages that contain "
    "information needed to answer the question. Be strict: topical overlap is not enough."
)
REWRITE_PROMPT = (
    "The search for this question found nothing useful in the GDPR. Rewrite it as a short "
    "search query using the regulation's own terms (e.g. 'controller', 'data subject', "
    "'supervisory authority', 'erasure')."
)
ANSWER_PROMPT = (
    "You are a GDPR assistant. Answer ONLY from the passages provided. Cite the article "
    "numbers you used. If the passages do not answer the question, say so. "
    "This is general information, not legal advice."
)


def _fmt(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.chunk.id}] {h.chunk.render()}" for h in hits)


def build_graph(
    retriever: Retriever,
    router: StructuredLLM,
    grader: StructuredLLM,
    answerer: StructuredLLM,
    top_k: int = 6,
    max_rewrites: int = 1,
    max_regenerations: int = 1,
    agentic: bool = True,
) -> Any:
    """Build the workflow. ``agentic=False`` gives a naive RAG baseline
    (retrieve -> generate) used in the evals for comparison."""

    def log(state: State, step: str, usage: Any = None) -> dict[str, Any]:
        out: dict[str, Any] = {"trace": [*state.get("trace", []), step]}
        if usage is not None:
            out["usage"] = [*state.get("usage", []), usage.as_dict()]
        return out

    def route(state: State) -> dict[str, Any]:
        res, usage = router.call(Route, ROUTER_PROMPT, state["question"], "route")
        return {"route": res.category, "query": state["question"], **log(state, "route", usage)}

    def retrieve(state: State) -> dict[str, Any]:
        return {"hits": retriever.search(state["query"], top_k), **log(state, "retrieve")}

    def grade(state: State) -> dict[str, Any]:
        hits = state["hits"]
        prompt = f"Question: {state['question']}\n\nPassages:\n{_fmt(hits)}"
        res, usage = grader.call(Grades, GRADER_PROMPT, prompt, "grade")
        keep = set(res.relevant_ids)
        return {"relevant": [h for h in hits if h.chunk.id in keep], **log(state, "grade", usage)}

    def rewrite(state: State) -> dict[str, Any]:
        res, usage = grader.call(Rewrite, REWRITE_PROMPT, state["question"], "rewrite")
        return {
            "query": res.query,
            "rewrites": state.get("rewrites", 0) + 1,
            **log(state, "rewrite", usage),
        }

    def generate(state: State) -> dict[str, Any]:
        prompt = f"Question: {state['question']}\n\nPassages:\n{_fmt(state['relevant'])}"
        if state.get("feedback"):
            prompt += f"\n\nFix this problem with your previous answer: {state['feedback']}"
        res, usage = answerer.call(Answer, ANSWER_PROMPT, prompt, "generate")
        return {
            "answer": res.answer,
            "citations": sorted(set(res.cited_articles)),
            **log(state, "generate", usage),
        }

    def verify(state: State) -> dict[str, Any]:
        """Deterministic guardrail: every cited article must be in the retrieved context."""
        allowed = {h.chunk.article for h in state["relevant"]}
        cited = state.get("citations", [])
        invalid = [a for a in cited if a not in allowed]
        out: dict[str, Any] = {"invalid_citations": invalid, **log(state, "verify")}
        if invalid:
            out["feedback"] = (
                f"You cited Article(s) {invalid}, which are not in the passages. "
                f"Only cite these articles: {sorted(allowed)}."
            )
            out["regenerations"] = state.get("regenerations", 0) + 1
        if not cited:
            out["citations"] = sorted(allowed)  # fall back to the passages actually used
        return out

    def finalize(state: State) -> dict[str, Any]:
        allowed = {h.chunk.article for h in state["relevant"]}
        return {"citations": [a for a in state.get("citations", []) if a in allowed]}

    def accept_all(state: State) -> dict[str, Any]:
        return {"relevant": state["hits"], **log(state, "accept_all")}

    def refuse(state: State) -> dict[str, Any]:
        return {"answer": OFF_TOPIC_REPLY, "citations": [], **log(state, "refuse")}

    def give_up(state: State) -> dict[str, Any]:
        return {"answer": NO_CONTEXT_REPLY, "citations": [], **log(state, "no_context")}

    # ---------- edges ----------
    def after_route(state: State) -> str:
        return "retrieve" if state["route"] == "gdpr" else "refuse"

    def after_grade(state: State) -> str:
        if state["relevant"]:
            return "generate"
        return "rewrite" if state.get("rewrites", 0) < max_rewrites else "give_up"

    def after_verify(state: State) -> str:
        if state.get("invalid_citations") and state.get("regenerations", 0) <= max_regenerations:
            return "generate"
        return "finalize"

    g = StateGraph(State)
    for name, fn in [
        ("route", route),
        ("retrieve", retrieve),
        ("grade", grade),
        ("rewrite", rewrite),
        ("generate", generate),
        ("verify", verify),
        ("finalize", finalize),
        ("accept_all", accept_all),
        ("refuse", refuse),
        ("give_up", give_up),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route, ["retrieve", "refuse"])
    g.add_edge("retrieve", "grade" if agentic else "accept_all")
    g.add_edge("accept_all", "generate")
    g.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "give_up"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "verify" if agentic else "finalize")
    g.add_conditional_edges("verify", after_verify, ["generate", "finalize"])
    g.add_edge("finalize", END)
    g.add_edge("refuse", END)
    g.add_edge("give_up", END)
    return g.compile()
