from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from src.scraper import ScrapedArticle

_WHITESPACE_TOKEN_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class IndexedRecord:
    article_id: str
    slug: str
    content_hash: str
    updated_at: str
    html_url: str
    document_name: str = ""


@dataclass(frozen=True)
class UpdatedItem:
    article: ScrapedArticle
    previous: IndexedRecord


@dataclass(frozen=True)
class DeltaPlan:
    added: list[ScrapedArticle]
    updated: list[UpdatedItem]
    skipped: list[ScrapedArticle]


def compute_content_hash(markdown: str) -> str:
    """Compute a deterministic SHA-256 hex digest over LF-normalized Markdown content."""
    normalized = markdown.replace("\r\n", "\n").replace("\r", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def estimate_chunk_count(
    markdown: str,
    max_tokens_per_chunk: int = 500,
    max_overlap_tokens: int = 75,
) -> int:
    """Estimate chunk count produced by Gemini File Search's WhiteSpaceConfig sliding window.

    Subword tokenizers average ~1.3 tokens per whitespace-delimited token across English
    technical Markdown (URLs, code blocks, punctuation). We apply a 1.3x subword factor
    and compute sliding-window chunks with stride = (max_tokens_per_chunk - max_overlap_tokens).
    """
    if max_tokens_per_chunk <= 0:
        raise ValueError("max_tokens_per_chunk must be positive")
    if max_overlap_tokens < 0 or max_overlap_tokens >= max_tokens_per_chunk:
        raise ValueError("max_overlap_tokens must satisfy 0 <= overlap < max_tokens_per_chunk")

    words = len(_WHITESPACE_TOKEN_RE.findall(markdown))
    if words == 0:
        return 0

    estimated_tokens = math.ceil(words * 1.3)
    if estimated_tokens <= max_tokens_per_chunk:
        return 1

    stride = max_tokens_per_chunk - max_overlap_tokens
    return 1 + math.ceil((estimated_tokens - max_tokens_per_chunk) / stride)


def compute_delta(
    scraped_articles: list[ScrapedArticle],
    existing_by_id: dict[str, IndexedRecord],
) -> DeltaPlan:
    """Classify scraped articles into added, updated, and skipped sets."""
    added: list[ScrapedArticle] = []
    updated: list[UpdatedItem] = []
    skipped: list[ScrapedArticle] = []

    for article in scraped_articles:
        current_hash = compute_content_hash(article.markdown)
        previous = existing_by_id.get(article.article_id)
        if previous is None:
            added.append(article)
        elif previous.content_hash != current_hash:
            updated.append(UpdatedItem(article=article, previous=previous))
        else:
            skipped.append(article)

    return DeltaPlan(added=added, updated=updated, skipped=skipped)


def load_local_manifest(manifest_path: Path) -> dict[str, IndexedRecord]:
    """Load local manifest fallback (used for offline dry-runs or diagnostics)."""
    if not manifest_path.is_file():
        return {}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    records: dict[str, IndexedRecord] = {}
    for article_id, entry in raw.get("articles", {}).items():
        records[str(article_id)] = IndexedRecord(
            article_id=str(entry.get("article_id", article_id)),
            slug=str(entry.get("slug", "")),
            content_hash=str(entry.get("content_hash", "")),
            updated_at=str(entry.get("updated_at", "")),
            html_url=str(entry.get("html_url", "")),
            document_name=str(entry.get("document_name", "")),
        )
    return records


def save_local_manifest(
    manifest_path: Path,
    store_name: str,
    records: dict[str, IndexedRecord],
) -> None:
    """Persist a local snapshot of synced store state."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "store_name": store_name,
        "article_count": len(records),
        "articles": {aid: asdict(rec) for aid, rec in sorted(records.items())},
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
