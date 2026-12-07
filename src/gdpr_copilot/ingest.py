"""Parse the official GDPR text (EUR-Lex HTML) into article-level chunks.

Run: uv run python -m gdpr_copilot.ingest   (also builds the embedding file)
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

ARTICLE_SPLIT = re.compile(r'<p[^>]*class="oj-ti-art"[^>]*>\s*Article\s+(\d+)\s*</p>')
SUBTITLE = re.compile(r'<p[^>]*class="oj-sti-art"[^>]*>(.*?)</p>', re.S)
CHAPTER = re.compile(r'<p[^>]*class="oj-ti-section-1"[^>]*>(.*?)</p>', re.S)
TAG = re.compile(r"<[^>]+>")
LIST_MARK = re.compile(r"\(([a-z]{1,4}|\d+)\)|\d+\.")
MAX_CHARS = 1500


@dataclass(frozen=True)
class Chunk:
    id: str
    article: int
    title: str
    text: str

    def render(self) -> str:
        return f"Article {self.article} ({self.title})\n{self.text}"


def _clean(fragment: str) -> str:
    fragment = re.sub(r"</p>|<br\s*/?>|</td>", "\n", fragment)
    fragment = re.sub(r"<[^>]*$", "", fragment)  # drop a tag cut off by the split
    text = html.unescape(TAG.sub(" ", fragment))
    lines = [re.sub(r"[ \t\xa0]+", " ", ln).strip() for ln in text.splitlines()]
    out: list[str] = []
    for ln in (ln for ln in lines if ln):
        if out and LIST_MARK.fullmatch(out[-1]):
            out[-1] = f"{out[-1]} {ln}"  # "(a)" + "the personal data ..." -> one line
        else:
            out.append(ln)
    return "\n".join(out)


def _split(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Pack paragraphs into pieces of at most ``limit`` characters."""
    parts: list[str] = []
    current = ""
    for para in text.split("\n"):
        if current and len(current) + len(para) + 1 > limit:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n{para}" if current else para
    if current:
        parts.append(current)
    return parts


def parse_articles(raw_html: str) -> list[Chunk]:
    pieces = ARTICLE_SPLIT.split(raw_html)
    chunks: list[Chunk] = []
    # pieces = [preamble, num1, body1, num2, body2, ...]
    for num, body in zip(pieces[1::2], pieces[2::2], strict=True):
        article = int(num)
        sub = SUBTITLE.search(body)
        title = _clean(sub.group(1)) if sub else ""
        if sub:
            body = body[sub.end() :]
        # stop at the next chapter/section heading or the signatures
        body = re.split(r'class="oj-ti-section-1"|class="oj-signatory"|class="oj-final"', body)[0]
        text = _clean(body)
        for i, part in enumerate(_split(text)):
            chunks.append(Chunk(id=f"art{article}-{i}", article=article, title=title, text=part))
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def main() -> None:
    from gdpr_copilot.config import Settings
    from gdpr_copilot.embeddings import build_embeddings

    settings = Settings()
    chunks = parse_articles(settings.source_html.read_text(encoding="utf-8"))
    save_chunks(chunks, settings.chunks_path)
    print(f"Parsed {len(chunks)} chunks from {len({c.article for c in chunks})} articles")
    build_embeddings(chunks, settings)


if __name__ == "__main__":
    main()
