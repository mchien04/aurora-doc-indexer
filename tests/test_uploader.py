from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.config import Settings, load_settings
from src.delta import compute_content_hash, compute_delta
from src.scraper import ScrapedArticle
from src.uploader import GeminiVectorStoreUploader


class _FakeDocumentsAPI:
    def __init__(self, initial_docs: list[Any]) -> None:
        self._docs = list(initial_docs)
        self.deleted_calls: list[tuple[str, Any]] = []

    def list(self, *, parent: str) -> list[Any]:
        assert parent.startswith("fileSearchStores/")
        return list(self._docs)

    def delete(self, *, name: str, config: Any = None) -> None:
        self.deleted_calls.append((name, config))


class _FakeStoresAPI:
    def __init__(self, stores: list[Any], docs: list[Any]) -> None:
        self._stores = list(stores)
        self.documents = _FakeDocumentsAPI(docs)
        self.uploads: list[dict[str, Any]] = []
        self._counter = 0

    def list(self) -> list[Any]:
        return list(self._stores)

    def create(self, *, config: dict[str, Any]) -> Any:
        store = SimpleNamespace(
            name="fileSearchStores/created-store-1",
            display_name=config["display_name"],
        )
        self._stores.append(store)
        return store

    def upload_to_file_search_store(
        self,
        *,
        file_search_store_name: str,
        file: Path,
        config: dict[str, Any],
    ) -> Any:
        self._counter += 1
        self.uploads.append(
            {
                "store": file_search_store_name,
                "file": Path(file),
                "config": config,
            }
        )
        return SimpleNamespace(
            done=True,
            error=None,
            response={"document_name": f"{file_search_store_name}/documents/new-doc-{self._counter}"},
        )


class _FakeGenAIClient:
    def __init__(self, stores: list[Any] | None = None, docs: list[Any] | None = None) -> None:
        self.file_search_stores = _FakeStoresAPI(stores or [], docs or [])
        self.operations = SimpleNamespace(get=lambda op: op)


def _meta(key: str, value: str) -> Any:
    return SimpleNamespace(key=key, string_value=value, numeric_value=None)


def test_uploader_stateless_delta_sync(tmp_path: Path) -> None:
    articles_dir = tmp_path / "articles"
    articles_dir.mkdir()

    unchanged_md = "# Keep Me\nArticle URL: https://support.optisigns.com/hc/en-us/articles/1\n\nSame text\n"
    updated_new_md = "# Update Me\nArticle URL: https://support.optisigns.com/hc/en-us/articles/2\n\nUpdated text!\n"
    added_md = "# New Guide\nArticle URL: https://support.optisigns.com/hc/en-us/articles/3\n\nFresh content\n"

    scraped = [
        ScrapedArticle("1", "keep-me", "Keep Me", "https://support.optisigns.com/1", "2026-12-01", unchanged_md),
        ScrapedArticle("2", "update-me", "Update Me", "https://support.optisigns.com/2", "2026-12-20", updated_new_md),
        ScrapedArticle("3", "new-guide", "New Guide", "https://support.optisigns.com/3", "2026-12-20", added_md),
    ]
    for art in scraped:
        (articles_dir / f"{art.slug}.md").write_text(art.markdown, encoding="utf-8")

    remote_docs = [
        SimpleNamespace(
            name="fileSearchStores/existing-store/documents/doc-1",
            display_name="keep-me.md",
            custom_metadata=[
                _meta("article_id", "1"),
                _meta("slug", "keep-me"),
                _meta("content_hash", compute_content_hash(unchanged_md)),
            ],
        ),
        SimpleNamespace(
            name="fileSearchStores/existing-store/documents/doc-2-old",
            display_name="update-me.md",
            custom_metadata=[
                _meta("article_id", "2"),
                _meta("slug", "update-me"),
                _meta("content_hash", compute_content_hash("old outdated markdown")),
            ],
        ),
    ]
    existing_store = SimpleNamespace(
        name="fileSearchStores/existing-store",
        display_name="optibot-support-kb",
    )
    fake_client = _FakeGenAIClient(stores=[existing_store], docs=remote_docs)

    settings = Settings(
        api_key="test-key",
        vector_store_name="optibot-support-kb",
        vector_store_id="",
        zendesk_base_url="https://support.optisigns.com",
        zendesk_locale="en-us",
        article_limit=30,
        max_tokens_per_chunk=500,
        max_overlap_tokens=75,
        articles_dir=articles_dir,
        manifest_path=tmp_path / "manifest.json",
        gemini_model="gemini-2.5-flash",
    )

    uploader = GeminiVectorStoreUploader(settings, client=fake_client)
    store_name, display_name = uploader.ensure_store()
    assert store_name == "fileSearchStores/existing-store"

    remote_index = uploader.fetch_remote_index(store_name)
    delta = compute_delta(scraped, remote_index)
    summary, final_records = uploader.apply_delta(
        store_name=store_name,
        store_display_name=display_name,
        scraped_articles=scraped,
        delta=delta,
        existing_records=remote_index,
    )

    assert summary.added == 1
    assert summary.updated == 1
    assert summary.skipped == 1
    assert summary.files_embedded == 2
    assert summary.chunks_embedded == 2
    assert summary.total_store_chunks == 3

    # Only added + updated files should be uploaded, with explicit text/markdown mime_type.
    uploaded_names = [u["config"]["display_name"] for u in fake_client.file_search_stores.uploads]
    assert sorted(uploaded_names) == ["new-guide.md", "update-me.md"]
    assert all(
        u["config"]["mime_type"] == "text/markdown" for u in fake_client.file_search_stores.uploads
    )

    # Replaced document must be force-deleted after new upload succeeds.
    assert fake_client.file_search_stores.documents.deleted_calls == [
        ("fileSearchStores/existing-store/documents/doc-2-old", {"force": True})
    ]
    assert len(final_records) == 3


def test_load_settings_accepts_docker_api_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "docker-secret-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = load_settings(require_api_key=True)
    assert cfg.api_key == "docker-secret-key"
