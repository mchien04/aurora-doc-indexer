from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from src.config import load_settings
from src.delta import (
    compute_delta,
    estimate_chunk_count,
    load_local_manifest,
    save_local_manifest,
)
from src.scraper import ScrapedArticle, scrape_zendesk_articles
from src.uploader import GeminiVectorStoreUploader


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )


def _write_markdown_files(articles: list[ScrapedArticle], articles_dir: Path) -> None:
    articles_dir.mkdir(parents=True, exist_ok=True)
    for article in articles:
        target = articles_dir / f"{article.slug}.md"
        target.write_text(article.markdown, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape OptiSigns Help Center to clean Markdown and sync deltas to Gemini File Search Store."
    )
    parser.add_argument(
        "--scrape-only",
        action="store_true",
        help="Only scrape and clean Markdown files locally without calling Gemini API.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute delta counts against remote store (or local manifest) without uploading.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Override ARTICLE_LIMIT (minimum 30).",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="Optional JSON path to write structured run summary artefact.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    logger = logging.getLogger("main")
    args = parse_args(argv)

    require_key = not args.scrape_only
    try:
        settings = load_settings(require_api_key=require_key)
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    limit = max(30, args.limit) if args.limit is not None else settings.article_limit

    logger.info(
        "Starting OptiBot KB sync (source=%s, target_articles=%d, chunk=%d/%d tokens)",
        settings.zendesk_base_url,
        limit,
        settings.max_tokens_per_chunk,
        settings.max_overlap_tokens,
    )

    articles = scrape_zendesk_articles(
        base_url=settings.zendesk_base_url,
        locale=settings.zendesk_locale,
        limit=limit,
    )
    if len(articles) < 30:
        logger.error("Expected >= 30 articles, but only scraped %d.", len(articles))
        return 1

    _write_markdown_files(articles, settings.articles_dir)
    logger.info("Saved %d clean Markdown files to %s", len(articles), settings.articles_dir)

    if args.scrape_only:
        total_chunks = sum(
            estimate_chunk_count(
                a.markdown,
                max_tokens_per_chunk=settings.max_tokens_per_chunk,
                max_overlap_tokens=settings.max_overlap_tokens,
            )
            for a in articles
        )
        logger.info(
            "Scrape-only mode complete | files=%d | estimated_chunks=%d",
            len(articles),
            total_chunks,
        )
        return 0

    uploader = GeminiVectorStoreUploader(settings)
    store_name, store_display_name = uploader.ensure_store()
    existing_records = uploader.fetch_remote_index(store_name)
    if not existing_records and settings.manifest_path.is_file():
        # Note: Only consult local manifest in dry-run; live store is authoritative when empty.
        if args.dry_run:
            existing_records = load_local_manifest(settings.manifest_path)

    delta = compute_delta(articles, existing_records)
    logger.info(
        "Delta detection summary | added=%d, updated=%d, skipped=%d",
        len(delta.added),
        len(delta.updated),
        len(delta.skipped),
    )

    if args.dry_run:
        dry_chunks = sum(
            estimate_chunk_count(
                a.markdown,
                max_tokens_per_chunk=settings.max_tokens_per_chunk,
                max_overlap_tokens=settings.max_overlap_tokens,
            )
            for a in [
                *delta.added,
                *(item.article for item in delta.updated),
            ]
        )
        logger.info(
            "Dry-run complete | store=%s | added=%d | updated=%d | skipped=%d | would_embed_files=%d | would_embed_chunks=%d",
            store_name,
            len(delta.added),
            len(delta.updated),
            len(delta.skipped),
            len(delta.added) + len(delta.updated),
            dry_chunks,
        )
        return 0

    summary, updated_records = uploader.apply_delta(
        store_name=store_name,
        store_display_name=store_display_name,
        scraped_articles=articles,
        delta=delta,
        existing_records=existing_records,
    )
    save_local_manifest(settings.manifest_path, store_name, updated_records)

    logger.info(
        "SYNC COMPLETE | store=%s (%s) | added=%d, updated=%d, skipped=%d | files_embedded=%d | chunks_embedded=%d | total_kb_chunks=%d",
        summary.store_display_name,
        summary.store_name,
        summary.added,
        summary.updated,
        summary.skipped,
        summary.files_embedded,
        summary.chunks_embedded,
        summary.total_store_chunks,
    )

    if args.report_path:
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        report_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **asdict(summary),
        }
        args.report_path.write_text(
            json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        logger.info("Wrote run summary artefact to %s", args.report_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
