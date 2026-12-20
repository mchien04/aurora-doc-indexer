from __future__ import annotations

import re
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Comment, Tag
from markdownify import MarkdownConverter

# Tags that never carry article documentation content.
_NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "nav",
    "aside",
    "footer",
    "header",
    "form",
    "button",
)

# Class/ID tokens indicating navigation, ads, voting widgets, or layout chrome.
_NOISE_CLASS_PATTERN = re.compile(
    r"(?:^|[-_\s])("
    r"breadcrumb|breadcrumbs|nav|navbar|navigation|sidebar|toc|table-of-contents|"
    r"article-votes|article-footer|article-relatives|article-subscribe|"
    r"share|social|ad|ads|advert|advertisement|banner|promo|cookie|popup|modal"
    r")(?:$|[-_\s])",
    re.IGNORECASE,
)

_YOUTUBE_EMBED_RE = re.compile(
    r"(?:youtube\.com/embed/|youtube-nocookie\.com/embed/|youtu\.be/)([A-Za-z0-9_-]{6,})",
    re.IGNORECASE,
)

_LANG_CLASS_RE = re.compile(r"(?:lang|language)-([a-zA-Z0-9_+-]+)", re.IGNORECASE)

_CALLOUT_LABELS = {"TIP", "PRO TIP", "NOTE", "WARNING", "IMPORTANT", "CAUTION", "INFO"}

_PROMO_BOILERPLATE_RE = re.compile(
    r"OptiSigns\s+is\s+(?:a|the)\s+leader\s+in\s+digital\s+signage",
    re.IGNORECASE,
)


class _ZendeskMarkdownConverter(MarkdownConverter):
    """Custom converter preserving relative links, fenced code blocks, and ATX headings."""

    def convert_pre(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        code_el = el.find("code")
        raw_code = (code_el or el).get_text()
        raw_code = raw_code.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
        if not raw_code.strip():
            return ""

        lang = _detect_code_language(el)
        if not lang and isinstance(code_el, Tag):
            lang = _detect_code_language(code_el)

        fence = "```"
        if "```" in raw_code:
            fence = "~~~~"
        return f"\n\n{fence}{lang}\n{raw_code}\n{fence}\n\n"


def _detect_code_language(tag: Tag) -> str:
    classes = tag.get("class") or []
    if isinstance(classes, str):
        classes = classes.split()
    for cls in classes:
        match = _LANG_CLASS_RE.search(cls)
        if match:
            return match.group(1).lower()
    return ""


def extract_slug(html_url: str, title: str, article_id: int | str | None = None) -> str:
    """Derive a clean, deterministic `<slug>` from Zendesk article URL or title."""
    slug_source = ""
    if html_url:
        path_tail = urlparse(html_url).path.rstrip("/").split("/")[-1]
        # Zendesk URLs typically look like: 360016374813-How-to-use-YouTube-App
        path_tail = re.sub(r"^\d+-", "", path_tail)
        slug_source = path_tail

    if not slug_source or slug_source.isdigit():
        slug_source = title or f"article-{article_id or 'unknown'}"

    slug = slug_source.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", slug).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    if not slug:
        slug = f"article-{article_id or 'unknown'}"
    return slug[:110].rstrip("-")


def _clean_dom(html_body: str) -> BeautifulSoup:
    soup = BeautifulSoup(html_body or "", "html.parser")

    # 1. Strip HTML comments.
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    # 2. Remove non-content tags completely.
    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()

    # 3. Remove elements matching nav/ad/widget classes or IDs.
    for tag in list(soup.find_all(True)):
        if not isinstance(tag, Tag) or tag.attrs is None:
            continue
        classes = tag.get("class") or []
        class_str = " ".join(classes) if isinstance(classes, list) else str(classes)
        id_str = str(tag.get("id") or "")
        role_str = str(tag.get("role") or "")
        combined = f"{class_str} {id_str} {role_str}"
        if _NOISE_CLASS_PATTERN.search(combined):
            tag.decompose()

    # 4. Convert embedded tutorial videos (e.g., YouTube iframes) into clean links; drop other iframes.
    for iframe in list(soup.find_all("iframe")):
        src = (iframe.get("src") or "").strip()
        yt_match = _YOUTUBE_EMBED_RE.search(src)
        if yt_match:
            video_url = f"https://www.youtube.com/watch?v={yt_match.group(1)}"
            replacement_p = soup.new_tag("p")
            link = soup.new_tag("a", href=video_url)
            link.string = "Watch Video Tutorial"
            replacement_p.append(link)
            iframe.replace_with(replacement_p)
        else:
            iframe.decompose()

    # 5. Strip base64 inline data-URI images (bloats vector chunks) and empty decorative images.
    for img in list(soup.find_all("img")):
        src = (img.get("src") or "").strip()
        if not src or src.startswith("data:"):
            img.decompose()
            continue
        if src.startswith("//"):
            img["src"] = f"https:{src}"

    # 6. Normalize links while strictly preserving relative links (/hc/..., #anchor, ../...).
    for anchor in list(soup.find_all("a")):
        href = (anchor.get("href") or "").strip()
        if href.lower().startswith("javascript:"):
            anchor.unwrap()
            continue
        if href.startswith("//"):
            anchor["href"] = f"https:{href}"
        # Remove empty anchor tags with no text and no nested image.
        if not anchor.get_text(strip=True) and not anchor.find("img"):
            anchor.decompose()

    # 7. Convert 1-column Zendesk callout tables (TIP / NOTE / WARNING) into clean blockquotes.
    for table in list(soup.find_all("table")):
        rows = table.find_all("tr")
        if not rows:
            table.decompose()
            continue
        if all(len(row.find_all(["td", "th"])) <= 1 for row in rows):
            first_text = rows[0].get_text(" ", strip=True).rstrip(":").upper()
            if first_text in _CALLOUT_LABELS and len(rows) >= 2:
                bq = soup.new_tag("blockquote")
                label_p = soup.new_tag("p")
                strong = soup.new_tag("strong")
                strong.string = f"{first_text}:"
                label_p.append(strong)
                for row in rows[1:]:
                    cell = row.find(["td", "th"])
                    if cell:
                        label_p.append(" ")
                        for child in list(cell.children):
                            label_p.append(child.extract())
                bq.append(label_p)
                table.replace_with(bq)

    # 8. Remove marketing SEO footer boilerplate ("OptiSigns is the leader in digital signage...").
    for p_tag in list(soup.find_all("p")):
        if _PROMO_BOILERPLATE_RE.search(p_tag.get_text(" ", strip=True)):
            prev = p_tag.find_previous_sibling()
            if isinstance(prev, Tag) and prev.name in ("h2", "h3", "h4"):
                heading_txt = prev.get_text(" ", strip=True).lower().rstrip("!.")
                if heading_txt in ("that's all", "thats all", "that\u2019s all"):
                    prev.decompose()
            p_tag.decompose()

    # 9. Normalize `<br>` inside `<pre>` blocks before Markdown conversion.
    for pre in soup.find_all("pre"):
        for br in pre.find_all("br"):
            br.replace_with("\n")

    # 10. Strip empty headings (e.g. `<h2>&nbsp;</h2>`) and normalize heading whitespace.
    for heading in list(soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])):
        cleaned_text = re.sub(r"\s+", " ", heading.get_text(" ", strip=True))
        if not cleaned_text:
            heading.decompose()
        else:
            # Preserve links inside headings if present; otherwise collapse internal newlines.
            if not heading.find("a") and not heading.find("code"):
                heading.string = cleaned_text

    return soup


def _postprocess_markdown(markdown_text: str) -> str:
    """Normalize whitespace outside fenced code blocks."""
    text = markdown_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    normalized_lines: list[str] = []
    in_fence = False
    fence_marker = ""

    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            normalized_lines.append(line.rstrip())
            continue

        if in_fence:
            normalized_lines.append(line.rstrip())
        else:
            # Replace non-breaking spaces outside code blocks and trim trailing whitespace.
            clean_line = line.replace("\u00a0", " ").rstrip()
            normalized_lines.append(clean_line)

    joined = "\n".join(normalized_lines)
    # Collapse 3+ consecutive blank lines down to a single blank line separator.
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def html_to_clean_markdown(
    html_body: str,
    *,
    title: str = "",
    article_url: str = "",
    updated_at: str = "",
) -> str:
    """Convert raw Zendesk article HTML into clean, RAG-ready Markdown."""
    soup = _clean_dom(html_body)

    converter = _ZendeskMarkdownConverter(
        heading_style="ATX",
        bullets="-",
        escape_underscores=False,
        escape_asterisks=False,
    )
    body_md = _postprocess_markdown(converter.convert_soup(soup))

    header_parts: list[str] = []
    if title.strip():
        header_parts.append(f"# {title.strip()}")
    if article_url.strip():
        header_parts.append(f"Article URL: {article_url.strip()}")
    if updated_at.strip():
        header_parts.append(f"Last Updated: {updated_at.strip()}")

    if header_parts:
        header_block = "\n".join(header_parts) + "\n\n---\n\n"
        return (header_block + body_md).strip() + "\n"

    return body_md + ("\n" if body_md else "")
