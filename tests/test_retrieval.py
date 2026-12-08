import numpy as np
import pytest

from gdpr_copilot.ingest import _split, parse_articles
from gdpr_copilot.retriever import HybridRetriever, rrf, tokenize

from .conftest import CHUNKS

HTML = """<p class="oj-ti-art">Article 1</p><p class="oj-sti-art">Subject-matter</p>
<p class="oj-normal">1. This Regulation lays down rules.</p>
<p class="oj-ti-art">Article 2</p><p class="oj-sti-art">Scope</p>
<table><tr><td><p class="oj-normal">(a)</p></td>
<td><p class="oj-normal">in the course of an activity;</p></td></tr></table>"""


class KeywordEmbedder:
    """Deterministic fake: one dimension per article keyword."""

    VOCAB = ("erasure", "breach", "officer")

    def embed_query(self, text: str) -> list[float]:
        return [1.0 if w in text.lower() else 0.0 for w in self.VOCAB]


def make(mode: str = "hybrid") -> HybridRetriever:
    vectors = np.eye(3, dtype=np.float32)  # chunk i <-> keyword i
    return HybridRetriever(CHUNKS, vectors, KeywordEmbedder(), mode=mode)  # type: ignore[arg-type]


def test_parse_articles_titles_and_list_markers() -> None:
    chunks = parse_articles(HTML)
    assert [(c.article, c.title) for c in chunks] == [(1, "Subject-matter"), (2, "Scope")]
    assert chunks[1].text == "(a) in the course of an activity;"


def test_split_respects_limit() -> None:
    parts = _split("\n".join(["x" * 40] * 10), limit=100)
    assert all(len(p) <= 100 for p in parts) and len(parts) == 5


def test_rrf_rewards_agreement() -> None:
    scores = rrf([[1, 2, 3], [1, 3, 2]])
    assert max(scores, key=lambda i: scores[i]) == 1


@pytest.mark.parametrize("mode", ["hybrid", "vector", "bm25"])
def test_search_finds_the_right_article(mode: str) -> None:
    hits = make(mode).search("what about a data breach notification", k=2)
    assert hits[0].chunk.article == 33


def test_mismatched_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        HybridRetriever(CHUNKS, np.eye(2, 3, dtype=np.float32), KeywordEmbedder())


def test_tokenize() -> None:
    assert tokenize("Art. 17: Right-to-erasure!") == ["art", "17", "right", "to", "erasure"]


def test_explicit_article_reference_is_pinned_first() -> None:
    hits = make("vector").search("What does Article 37(1) say about a data breach?", k=2)
    assert hits[0].chunk.article == 37
