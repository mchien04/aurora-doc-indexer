from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai

from src.config import Settings
from src.delta import (
    DeltaPlan,
    IndexedRecord,
    compute_content_hash,
    estimate_chunk_count,
)
from src.scraper import ScrapedArticle

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SyncSummary:
    store_name: str
    store_display_name: str
    total_scraped: int
    added: int
    updated: int
    skipped: int
    files_embedded: int
    chunks_embedded: int
    total_store_chunks: int


def _extract_metadata_map(doc: Any) -> dict[str, str]:
    """Extract custom_metadata key-value pairs from a Gemini FileSearchStore Document."""
    result: dict[str, str] = {}
    items = getattr(doc, "custom_metadata", None) or []
    for item in items:
        key = getattr(item, "key", None)
        if not key:
            continue
        str_val = getattr(item, "string_value", None)
        num_val = getattr(item, "numeric_value", None)
        if str_val is not None:
            result[str(key)] = str(str_val)
        elif num_val is not None:
            result[str(key)] = str(num_val)
    return result


class GeminiVectorStoreUploader:
    """Stateless delta uploader backed by Google Gemini File Search Stores."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self.client = client or genai.Client(api_key=settings.api_key)

    def ensure_store(self) -> tuple[str, str]:
        """Find existing File Search Store by ID or display_name, or create a new one."""
        if self.settings.vector_store_id:
            store = self.client.file_search_stores.get(name=self.settings.vector_store_id)
            store_name = str(store.name)
            display = str(getattr(store, "display_name", "") or self.settings.vector_store_name)
            logger.info("Using pinned File Search Store: %s (%s)", display, store_name)
            return store_name, display

        for store in self.client.file_search_stores.list():
            display = str(getattr(store, "display_name", "") or "")
            if display == self.settings.vector_store_name and getattr(store, "name", None):
                store_name = str(store.name)
                logger.info("Reusing existing File Search Store: %s (%s)", display, store_name)
                return store_name, display

        created = self.client.file_search_stores.create(
            config={"display_name": self.settings.vector_store_name}
        )
        store_name = str(created.name)
        logger.info(
            "Created new File Search Store: %s (%s)",
            self.settings.vector_store_name,
            store_name,
        )
        return store_name, self.settings.vector_store_name

    def fetch_remote_index(self, store_name: str) -> dict[str, IndexedRecord]:
        """Reconstruct indexed article state directly from remote File Search Store metadata."""
        records: dict[str, IndexedRecord] = {}
        duplicate_doc_names: list[str] = []

        for doc in self.client.file_search_stores.documents.list(parent=store_name):
            doc_name = str(getattr(doc, "name", "") or "")
            meta = _extract_metadata_map(doc)
            article_id = meta.get("article_id", "").strip()
            content_hash = meta.get("content_hash", "").strip()
            if not article_id or not content_hash:
                continue

            if article_id in records:
                # Keep the first/latest record and schedule stale duplicate cleanup.
                duplicate_doc_names.append(doc_name)
                continue

            slug = meta.get("slug") or str(getattr(doc, "display_name", "")).removesuffix(".md")
            records[article_id] = IndexedRecord(
                article_id=article_id,
                slug=slug,
                content_hash=content_hash,
                updated_at=meta.get("updated_at", ""),
                html_url=meta.get("article_url", ""),
                document_name=doc_name,
            )

        for dup_name in duplicate_doc_names:
            if dup_name:
                self._delete_document_safe(dup_name)

        logger.info(
            "Loaded %d existing indexed documents from remote store %s",
            len(records),
            store_name,
        )
        return records

    def _delete_document_safe(self, document_name: str) -> None:
        if not document_name:
            return
        try:
            self.client.file_search_stores.documents.delete(
                name=document_name,
                config={"force": True},
            )
            logger.info("Deleted outdated remote document: %s", document_name)
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.warning("Could not delete old document %s: %s", document_name, exc)

    def _upload_single_article(
        self,
        store_name: str,
        article: ScrapedArticle,
        article_path: Path,
        content_hash: str,
        max_retries: int = 3,
    ) -> Any:
        upload_config = {
            "display_name": f"{article.slug}.md",
            "mime_type": "text/markdown",
            "chunking_config": {
                "white_space_config": {
                    "max_tokens_per_chunk": self.settings.max_tokens_per_chunk,
                    "max_overlap_tokens": self.settings.max_overlap_tokens,
                }
            },
            "custom_metadata": [
                {"key": "article_id", "string_value": article.article_id},
                {"key": "slug", "string_value": article.slug},
                {"key": "content_hash", "string_value": content_hash},
                {"key": "updated_at", "string_value": article.updated_at},
                {"key": "article_url", "string_value": article.html_url[:500]},
            ],
        }

        for attempt in range(1, max_retries + 1):
            try:
                return self.client.file_search_stores.upload_to_file_search_store(
                    file_search_store_name=store_name,
                    file=article_path,
                    config=upload_config,
                )
            except Exception as exc:
                if attempt == max_retries:
                    raise
                sleep_s = 2.0 * attempt
                logger.warning(
                    "Upload attempt %d/%d failed for %s (%s); retrying in %.1fs...",
                    attempt,
                    max_retries,
                    article.slug,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)
        raise RuntimeError(f"Unreachable upload retry loop for {article.slug}")

    def _wait_for_operation(self, operation: Any, slug: str, timeout_s: float = 180.0) -> str:
        deadline = time.monotonic() + timeout_s
        current_op = operation
        while not getattr(current_op, "done", False):
            if time.monotonic() > deadline:
                raise TimeoutError(f"Indexing operation timed out for {slug}")
            time.sleep(1.5)
            current_op = self.client.operations.get(current_op)

        error = getattr(current_op, "error", None)
        if error:
            raise RuntimeError(f"Gemini indexing failed for {slug}: {error}")

        response = getattr(current_op, "response", None)
        if isinstance(response, dict):
            return str(response.get("document_name") or response.get("documentName") or "")
        return str(getattr(response, "document_name", "") or "")

    def apply_delta(
        self,
        store_name: str,
        store_display_name: str,
        scraped_articles: list[ScrapedArticle],
        delta: DeltaPlan,
        existing_records: dict[str, IndexedRecord],
        batch_size: int = 5,
    ) -> tuple[SyncSummary, dict[str, IndexedRecord]]:
        """Upload only added & updated Markdown files in batches, delete replaced docs, and log chunks."""
        updated_records = dict(existing_records)
        files_embedded = 0
        chunks_embedded = 0

        work_queue: list[tuple[str, ScrapedArticle, str]] = []
        for article in delta.added:
            work_queue.append(("added", article, ""))
        for item in delta.updated:
            work_queue.append(("updated", item.article, item.previous.document_name))

        for start in range(0, len(work_queue), batch_size):
            batch = work_queue[start : start + batch_size]
            pending_ops: list[tuple[str, ScrapedArticle, str, str, int, Any]] = []

            for action, article, old_doc_name in batch:
                article_path = self.settings.articles_dir / f"{article.slug}.md"
                content_hash = compute_content_hash(article.markdown)
                est_chunks = estimate_chunk_count(
                    article.markdown,
                    max_tokens_per_chunk=self.settings.max_tokens_per_chunk,
                    max_overlap_tokens=self.settings.max_overlap_tokens,
                )
                op = self._upload_single_article(
                    store_name=store_name,
                    article=article,
                    article_path=article_path,
                    content_hash=content_hash,
                )
                pending_ops.append((action, article, old_doc_name, content_hash, est_chunks, op))

            for action, article, old_doc_name, content_hash, est_chunks, op in pending_ops:
                new_doc_name = self._wait_for_operation(op, slug=article.slug)
                if action == "updated" and old_doc_name and old_doc_name != new_doc_name:
                    self._delete_document_safe(old_doc_name)

                updated_records[article.article_id] = IndexedRecord(
                    article_id=article.article_id,
                    slug=article.slug,
                    content_hash=content_hash,
                    updated_at=article.updated_at,
                    html_url=article.html_url,
                    document_name=new_doc_name,
                )
                files_embedded += 1
                chunks_embedded += est_chunks
                logger.info(
                    "[%s] %s.md -> embedded (%d chunks)",
                    action.upper(),
                    article.slug,
                    est_chunks,
                )

        total_store_chunks = sum(
            estimate_chunk_count(
                a.markdown,
                max_tokens_per_chunk=self.settings.max_tokens_per_chunk,
                max_overlap_tokens=self.settings.max_overlap_tokens,
            )
            for a in scraped_articles
        )

        summary = SyncSummary(
            store_name=store_name,
            store_display_name=store_display_name,
            total_scraped=len(scraped_articles),
            added=len(delta.added),
            updated=len(delta.updated),
            skipped=len(delta.skipped),
            files_embedded=files_embedded,
            chunks_embedded=chunks_embedded,
            total_store_chunks=total_store_chunks,
        )
        return summary, updated_records
