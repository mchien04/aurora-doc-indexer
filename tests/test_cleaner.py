from __future__ import annotations

from src.cleaner import extract_slug, html_to_clean_markdown


def test_preserves_relative_links_headings_and_code_blocks() -> None:
    raw_html = """
    <nav class="breadcrumbs"><a href="/hc/en-us">Home</a></nav>
    <div class="ad-banner">Buy Pro Now!</div>
    <h2>Getting   Started</h2>
    <p>Read the <a href="/hc/en-us/articles/12345-Setup-Guide">Setup Guide</a> or jump to <a href="#pair">Pair</a>.</p>
    <pre><code class="language-json">{
  "deviceName": "Lobby TV",
  "orientation": "LANDSCAPE"
}</code></pre>
    <div class="article-votes">Was this article helpful?</div>
    <script>window.trackAds();</script>
    """

    md = html_to_clean_markdown(
        raw_html,
        title="Screen Pairing Guide",
        article_url="https://support.optisigns.com/hc/en-us/articles/999-Screen-Pairing-Guide",
        updated_at="2026-12-01T00:00:00Z",
    )

    assert "# Screen Pairing Guide" in md
    assert "Article URL: https://support.optisigns.com/hc/en-us/articles/999-Screen-Pairing-Guide" in md
    assert "## Getting Started" in md
    # Relative links must remain untouched.
    assert "[Setup Guide](/hc/en-us/articles/12345-Setup-Guide)" in md
    assert "[Pair](#pair)" in md
    # Code blocks must remain fenced with language tag.
    assert '```json\n{\n  "deviceName": "Lobby TV",\n  "orientation": "LANDSCAPE"\n}\n```' in md
    # Nav, ads, votes, and scripts must be stripped.
    assert "Home" not in md
    assert "Buy Pro Now" not in md
    assert "Was this article helpful" not in md
    assert "trackAds" not in md


def test_converts_zendesk_callout_tables_and_youtube_iframes() -> None:
    raw_html = """
    <table>
      <tr><td><strong>TIP</strong></td></tr>
      <tr><td>Paste a Shorts URL directly into the YouTube app.</td></tr>
    </table>
    <iframe src="https://www.youtube.com/embed/bW9P81uNlwQ"></iframe>
    <img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA" alt="inline bloat" />
    <h3>That’s all!</h3>
    <p>OptiSigns is the leader in digital signage software. Contact us anytime.</p>
    """

    md = html_to_clean_markdown(raw_html, title="YouTube App")

    assert "> **TIP:** Paste a Shorts URL directly into the YouTube app." in md
    assert "[Watch Video Tutorial](https://www.youtube.com/watch?v=bW9P81uNlwQ)" in md
    assert "data:image" not in md
    assert "leader in digital signage" not in md
    assert "That’s all" not in md


def test_extract_slug_handles_zendesk_urls_and_fallbacks() -> None:
    assert (
        extract_slug(
            "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
            "How to Use YouTube with OptiSigns",
        )
        == "how-to-use-youtube-with-optisigns"
    )
    assert extract_slug("", "Split Screen & Zones (v2)!", article_id=42) == "split-screen-zones-v2"
