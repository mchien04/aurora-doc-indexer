from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from src.cleaner import extract_slug, html_to_clean_markdown

logger = logging.getLogger(__name__)

# Priority search queries to guarantee coverage of core user questions (including the YouTube test).
PRIORITY_SEARCH_QUERIES = (
    "How to use YouTube",
    "Getting Started",
    "Playlist",
    "Schedule",
)


@dataclass(frozen=True)
class ScrapedArticle:
    article_id: str
    slug: str
    title: str
    html_url: str
    updated_at: str
    markdown: str


def _request_json_with_retry(
    client: httpx.Client,
    url: str,
    params: dict[str, Any] | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    for attempt in range(1, max_retries + 1):
        try:
            response = client.get(url, params=params)
            if response.status_code == 429:
                retry_after = int(response.headers.get("Retry-After", "3"))
                logger.warning("Rate limited by Zendesk API; sleeping %ss...", retry_after)
                time.sleep(retry_after)
                continue
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            if attempt == max_retries:
                raise
            backoff = 1.5 * attempt
            logger.warning("Zendesk request failed (%s), retrying in %.1fs...", exc, backoff)
            time.sleep(backoff)
    return {}


def _is_usable_article(raw: dict[str, Any]) -> bool:
    if raw.get("draft") is True:
        return False
    body = (raw.get("body") or "").strip()
    title = (raw.get("title") or "").strip()
    html_url = (raw.get("html_url") or "").strip()
    return bool(body and title and html_url)


def scrape_zendesk_articles(
    base_url: str,
    locale: str = "en-us",
    limit: int = 45,
) -> list[ScrapedArticle]:
    """Fetch >= `limit` published articles from Zendesk Help Center API and normalize to Markdown."""
    raw_by_id: dict[int, dict[str, Any]] = {}

    headers = {
        "Accept": "application/json",
        "User-Agent": "HeliosKBSync/1.0 (+https://github.com)",
    }

    with httpx.Client(headers=headers, timeout=30.0, follow_redirects=True) as client:
        # 1. Fetch priority core documentation topics first so essential guides (e.g. YouTube) are always included.
        search_url = f"{base_url}/api/v2/help_center/articles/search.json"
        for query in PRIORITY_SEARCH_QUERIES:
            if len(raw_by_id) >= limit:
                break
            try:
                payload = _request_json_with_retry(
                    client,
                    search_url,
                    params={"query": query, "locale": locale, "per_page": 6},
                )
                for item in payload.get("results", []):
                    if _is_usable_article(item):
                        raw_by_id[int(item["id"])] = item
            except httpx.HTTPError as exc:
                logger.warning("Priority search query %r skipped due to error: %s", query, exc)

        # 2. Fill up to `limit` with the most recently updated Help Center articles
        # so daily runs naturally pick up newly created or edited articles.
        next_url: str | None = f"{base_url}/api/v2/help_center/{locale}/articles.json"
        params: dict[str, Any] | None = {
            "per_page": min(100, max(limit, 50)),
            "sort_by": "updated_at",
            "sort_order": "desc",
        }

        while next_url and len(raw_by_id) < limit:
            payload = _request_json_with_retry(client, next_url, params=params)
            params = None  # `next_page` from Zendesk already includes query parameters
            for item in payload.get("articles", []):
                if _is_usable_article(item):
                    raw_by_id[int(item["id"])] = item
                    if len(raw_by_id) >= limit:
                        break
            next_url = payload.get("next_page")

    # Assign collision-free `<slug>.md` names deterministically (ordered by article_id).
    used_slugs: set[str] = set()
    articles: list[ScrapedArticle] = []

    for article_id in sorted(raw_by_id):
        raw = raw_by_id[article_id]
        title = str(raw["title"]).strip()
        html_url = str(raw["html_url"]).strip()
        updated_at = str(raw.get("updated_at") or "").strip()

        base_slug = extract_slug(html_url, title, article_id=article_id)
        slug = base_slug
        if slug in used_slugs:
            slug = f"{base_slug}-{article_id}"
        used_slugs.add(slug)

        markdown = html_to_clean_markdown(
            str(raw.get("body") or ""),
            title=title,
            article_url=html_url,
            updated_at=updated_at,
        )

        articles.append(
            ScrapedArticle(
                article_id=str(article_id),
                slug=slug,
                title=title,
                html_url=html_url,
                updated_at=updated_at,
                markdown=markdown,
            )
        )

    logger.info("Scraped and normalized %d articles from %s", len(articles), base_url)
    return articles
