# Helios KB Sync — Support Bot Knowledge Pipeline

Automated Help Center scraper (`>= 30` articles -> `45` curated articles), clean Markdown normalizer, and **stateless delta uploader** for **Google Gemini File Search Stores** + **Google AI Studio**.

## 1. Architecture & Chunking Strategy
- **Ingestion & Normalization (`src/scraper.py`, `src/cleaner.py`):** Pulls 45 published articles via the Zendesk Help Center API v2, removes navigation/ads/voting chrome/base64 bloat/SEO footers, converts single-column Zendesk callout tables (`TIP`/`NOTE`) to blockquotes, preserves relative links (`/hc/...`, `#anchor`), ATX headings, and fenced code blocks, and prepends a canonical `Article URL:` header so the assistant cites exact URLs.
- **Chunking Strategy (`500` max tokens, `75` token overlap):** Configured via Gemini File Search `WhiteSpaceConfig(max_tokens_per_chunk=500, max_overlap_tokens=75)`. Help Center guides consist of concise procedural sections (300–1,500 words); a 500-token window keeps complete step-by-step instructions together while a 75-token (15%) overlap preserves context across section boundaries. Each run logs exact `files_embedded` and `chunks_embedded`.
- **Stateless Delta Sync (`src/delta.py`, `src/uploader.py`):** Stores `article_id`, `slug`, `updated_at`, and SHA-256 `content_hash` inside each remote document's `custom_metadata` on Gemini File Search Store. Even inside ephemeral daily containers with no persistent disk, `main.py` reconstructs remote hashes via API, uploading only `added` and `updated` articles (force-deleting superseded remote docs) and skipping unchanged articles.

## 2. Setup
1. Create a free API key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.sample` to `.env` and set `API_KEY=<your_key>`.
3. Run `python main.py` to create the `optibot-support-kb` Gemini File Search Store (`fileSearchStores/optibotsupportkb-vw670v6drmaq`) and upload all 45 Markdown articles via API. Query the store in **Google AI Studio Build** (`aistudio.google.com/apps`) or locally via `python chat_ui.py` using the verbatim System Prompt in `src/config.py`.

## 3. Run Locally & via Docker
```bash
# Local Python (uv or pip)
pip install -r requirements.txt
python main.py                  # Full scrape + stateless delta upload (exits 0)
python chat_ui.py               # Local OptiBot Playground + Store Inspector (localhost:8501)
python verify_assistant.py      # CLI sanity check ("How do I add a YouTube video?")
pytest -v                       # Run unit test suite

# Docker (runs once and exits 0)
docker build -t main.py .
docker run --rm -e API_KEY="YOUR_GEMINI_API_KEY" main.py
```

## 4. Daily Scheduled Job Logs & Last Run Artefact
- **Schedule:** Runs once daily at `06:00 UTC` via Dockerized GitHub Actions ([`.github/workflows/daily_sync.yml`](.github/workflows/daily_sync.yml)), publishing `added, updated, skipped` counts to the Job Summary and uploading `sync_run.log` + `last_run_summary.json` as `daily-kb-sync-artefact`.
- **Public Daily Job Logs:** [Daily KB Delta Sync Workflow](https://github.com/mchien04/aurora-doc-indexer/actions/workflows/daily_sync.yml) ([Latest verified run #1](https://github.com/mchien04/aurora-doc-indexer/actions/runs/50677212037))

## 5. Assistant Sanity Check Screenshot
Prompt tested in Google AI Studio: **"How do I add a YouTube video?"**

![OptiBot Assistant answering sample question with cited URLs](assets/assistant_screenshot.png)
