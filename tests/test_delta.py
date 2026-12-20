from __future__ import annotations

from pathlib import Path

import pytest

from src.delta import (
    IndexedRecord,
    compute_content_hash,
    compute_delta,
    estimate_chunk_count,
    load_local_manifest,
    save_local_manifest,
)
from src.scraper import ScrapedArticle


def _make_article(article_id: str, slug: str, markdown: str) -> ScrapedArticle:
    return ScrapedArticle(
        article_id=article_id,
        slug=slug,
        title=slug.replace("-", " ").title(),
        html_url=f"https://support.optisigns.com/hc/en-us/articles/{article_id}-{slug}",
        updated_at="2026-12-20T00:00:00Z",
        markdown=markdown,
    )


def test_content_hash_normalizes_crlf_and_lf() -> None:
    assert compute_content_hash("# Title\r\n\r\nHello world\r\n") == compute_content_hash(
        "# Title\n\nHello world\n"
    )


def test_estimate_chunk_count_sliding_window() -> None:
    assert estimate_chunk_count("", max_tokens_per_chunk=500, max_overlap_tokens=75) == 0
    short_doc = " ".join(["word"] * 100)
    assert estimate_chunk_count(short_doc, max_tokens_per_chunk=500, max_overlap_tokens=75) == 1

    long_doc = " ".join(["token"] * 1000)  # ~1300 subword tokens -> 3 chunks at 500/75
    assert estimate_chunk_count(long_doc, max_tokens_per_chunk=500, max_overlap_tokens=75) == 3

    with pytest.raises(ValueError):
        estimate_chunk_count("hello", max_tokens_per_chunk=100, max_overlap_tokens=100)


def test_compute_delta_classifies_added_updated_skipped() -> None:
    a_unchanged = _make_article("1", "getting-started", "# Getting Started\nSame body")
    a_updated = _make_article("2", "youtube-app", "# YouTube App\nNew updated body!")
    a_added = _make_article("3", "playlists", "# Playlists\nBrand new article")

    existing = {
        "1": IndexedRecord(
            article_id="1",
            slug="getting-started",
            content_hash=compute_content_hash(a_unchanged.markdown),
            updated_at="2026-12-10T00:00:00Z",
            html_url=a_unchanged.html_url,
            document_name="fileSearchStores/s1/documents/doc1",
        ),
        "2": IndexedRecord(
            article_id="2",
            slug="youtube-app",
            content_hash=compute_content_hash("# YouTube App\nOld body"),
            updated_at="2026-12-01T00:00:00Z",
            html_url=a_updated.html_url,
            document_name="fileSearchStores/s1/documents/doc2-old",
        ),
    }

    delta = compute_delta([a_unchanged, a_updated, a_added], existing)

    assert [a.article_id for a in delta.added] == ["3"]
    assert [u.article.article_id for u in delta.updated] == ["2"]
    assert delta.updated[0].previous.document_name == "fileSearchStores/s1/documents/doc2-old"
    assert [a.article_id for a in delta.skipped] == ["1"]


def test_manifest_roundtrip(tmp_path: Path) -> None:
    manifest_file = tmp_path / "manifest.json"
    original = {
        "10": IndexedRecord(
            article_id="10",
            slug="sample",
            content_hash="abc123",
            updated_at="2026-12-20T00:00:00Z",
            html_url="https://support.optisigns.com/hc/en-us/articles/10-sample",
            document_name="fileSearchStores/store/documents/doc10",
        )
    }
    save_local_manifest(manifest_file, "fileSearchStores/store", original)
    loaded = load_local_manifest(manifest_file)
    assert loaded == original
