from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Verbatim system prompt required by Section 2 of the specification.
VERBATIM_SYSTEM_PROMPT = """You are OptiBot, the customer-support bot for OptiSigns.com.
• Tone: helpful, factual, concise.
• Only answer using the uploaded docs.
• Max 5 bullet points; else link to the doc.
• Cite up to 3 "Article URL:" lines per reply."""


@dataclass(frozen=True)
class Settings:
    api_key: str
    vector_store_name: str
    vector_store_id: str
    zendesk_base_url: str
    zendesk_locale: str
    article_limit: int
    max_tokens_per_chunk: int
    max_overlap_tokens: int
    articles_dir: Path
    manifest_path: Path
    gemini_model: str


def load_settings(require_api_key: bool = True) -> Settings:
    """Load runtime configuration from environment variables and optional .env file."""
    load_dotenv(override=False)

    # Support `-e API_KEY=...` (per Docker deliverable spec) as well as standard Gemini env vars.
    api_key = (
        os.getenv("API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or ""
    ).strip()

    if require_api_key and not api_key:
        raise ValueError(
            "Missing API key. Pass `-e API_KEY=...` or set API_KEY / GEMINI_API_KEY in .env."
        )
    if require_api_key and (len(api_key) < 10 or not re.fullmatch(r"[A-Za-z0-9_.\-]+", api_key)):
        raise ValueError(
            "API_KEY looks malformed (contains control characters or is too short). "
            "Check your .env file or -e API_KEY=... value."
        )

    article_limit = max(30, int(os.getenv("ARTICLE_LIMIT", "45")))
    max_tokens_per_chunk = int(os.getenv("MAX_TOKENS_PER_CHUNK", "500"))
    max_overlap_tokens = int(os.getenv("MAX_OVERLAP_TOKENS", "75"))

    return Settings(
        api_key=api_key,
        vector_store_name=os.getenv("VECTOR_STORE_NAME", "optibot-support-kb").strip(),
        vector_store_id=os.getenv("VECTOR_STORE_ID", "").strip(),
        zendesk_base_url=os.getenv("ZENDESK_BASE_URL", "https://support.optisigns.com").rstrip("/"),
        zendesk_locale=os.getenv("ZENDESK_LOCALE", "en-us").strip(),
        article_limit=article_limit,
        max_tokens_per_chunk=max_tokens_per_chunk,
        max_overlap_tokens=max_overlap_tokens,
        articles_dir=Path(os.getenv("ARTICLES_DIR", "data/articles")),
        manifest_path=Path(os.getenv("MANIFEST_PATH", "data/manifest.json")),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
    )
