from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

import docker_entrypoint
import main as main_module
from src.scraper import ScrapedArticle
from src.uploader import SyncSummary


def test_main_end_to_end_exits_zero_and_writes_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_KEY", "fake-gemini-key")
    monkeypatch.setenv("ARTICLES_DIR", str(tmp_path / "articles"))
    monkeypatch.setenv("MANIFEST_PATH", str(tmp_path / "manifest.json"))

    fake_articles = [
        ScrapedArticle(
            article_id=str(i),
            slug=f"article-{i}",
            title=f"Article {i}",
            html_url=f"https://support.optisigns.com/hc/en-us/articles/{i}",
            updated_at="2026-12-20T00:00:00Z",
            markdown=f"# Article {i}\nArticle URL: https://support.optisigns.com/hc/en-us/articles/{i}\n\nBody {i}\n",
        )
        for i in range(1, 32)
    ]

    fake_summary = SyncSummary(
        store_name="fileSearchStores/store-123",
        store_display_name="optibot-support-kb",
        total_scraped=31,
        added=31,
        updated=0,
        skipped=0,
        files_embedded=31,
        chunks_embedded=31,
        total_store_chunks=31,
    )

    report_file = tmp_path / "run_report.json"

    with (
        patch("main.scrape_zendesk_articles", return_value=fake_articles),
        patch.object(
            main_module.GeminiVectorStoreUploader,
            "ensure_store",
            return_value=("fileSearchStores/store-123", "optibot-support-kb"),
        ),
        patch.object(
            main_module.GeminiVectorStoreUploader,
            "fetch_remote_index",
            return_value={},
        ),
        patch.object(
            main_module.GeminiVectorStoreUploader,
            "apply_delta",
            return_value=(fake_summary, {}),
        ),
    ):
        exit_code = main_module.main(["--report-path", str(report_file)])

    assert exit_code == 0
    assert report_file.is_file()
    report_data = json.loads(report_file.read_text(encoding="utf-8"))
    assert report_data["added"] == 31
    assert report_data["updated"] == 0
    assert report_data["skipped"] == 0
    assert report_data["files_embedded"] == 31


@pytest.mark.parametrize(
    ("cli_args", "expected_target"),
    [
        ([], ["main.py"]),
        (["main.py"], ["main.py"]),
        (["--scrape-only"], ["--scrape-only"]),
    ],
)
def test_docker_entrypoint_routes_python_invocations(
    monkeypatch: pytest.MonkeyPatch,
    cli_args: list[str],
    expected_target: list[str],
) -> None:
    captured: list[tuple[str, list[str]]] = []

    def _fake_execvp(file: str, args: list[str]) -> None:
        captured.append((file, args))

    monkeypatch.setattr("sys.argv", ["docker_entrypoint.py", *cli_args])
    monkeypatch.setattr("os.execvp", _fake_execvp)

    docker_entrypoint.main()
    assert len(captured) == 1
    assert captured[0][1][1:] == expected_target
