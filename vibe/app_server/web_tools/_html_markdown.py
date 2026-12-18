"""HTML sanitization and Markdown conversion for ``web_fetch``.

Kept apart from ``_html`` so bs4 and markdownify load on the first HTML fetch,
not in every app server.
"""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup, Comment, Tag
from markdownify import MarkdownConverter

_MIN_MAIN_TEXT_CHARS = 100

_STRIP_TAGS = frozenset({
    "script",
    "style",
    "noscript",
    "template",
    "iframe",
    "object",
    "embed",
})

_HIDDEN_STYLE_RE = re.compile(
    r"(?:^|;)\s*(?:"
    r"display\s*:\s*none"
    r"|visibility\s*:\s*hidden"
    r"|opacity\s*:\s*0(?:\.0+)?(?=\s*(?:!important)?\s*(?:;|$))"
    r"|font-size\s*:\s*0(?:\.0+)?(?:px|em|rem|pt|%|ex|ch|vw|vh)?(?=\s*(?:!important)?\s*(?:;|$))"
    r"|color\s*:\s*transparent(?=\s*(?:!important)?\s*(?:;|$))"
    r")\s*(?:!important)?\s*(?:;|$)",
    re.IGNORECASE,
)
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


class _SanitizedMarkdownConverter(MarkdownConverter):
    """Markdown converter that strips embedded media and keeps image alt text only."""

    def convert_img(self, el: Tag, text: str, parent_tags: set[str]) -> str:
        alt = el.attrs.get("alt")
        if isinstance(alt, str) and (cleaned := alt.strip()):
            return cleaned
        return ""


def _is_hidden_element(tag: Tag) -> bool:
    if tag.has_attr("hidden"):
        return True
    aria_hidden = tag.attrs.get("aria-hidden")
    if isinstance(aria_hidden, str) and aria_hidden.strip().lower() == "true":
        return True
    style = tag.attrs.get("style")
    return isinstance(style, str) and bool(_HIDDEN_STYLE_RE.search(style))


def _select_main_root(soup: BeautifulSoup) -> Tag | BeautifulSoup:
    body = soup.body
    container: Tag | BeautifulSoup = body if body is not None else soup
    full_text_len = len(container.get_text(" ", strip=True))
    for selector in ("main", "article", '[role="main"]'):
        candidate = container.select_one(selector)
        if candidate is None:
            continue
        candidate_len = len(candidate.get_text(" ", strip=True))
        if candidate_len >= _MIN_MAIN_TEXT_CHARS or (
            full_text_len > 0 and candidate_len >= full_text_len * 0.3
        ):
            return candidate
    return container


def _absolutize_links(root: Tag | BeautifulSoup, base_url: str) -> None:
    for anchor in root.find_all("a", href=True):
        if not isinstance(anchor, Tag):
            continue
        href = anchor.attrs.get("href")
        if not isinstance(href, str):
            continue
        stripped = href.strip()
        if not stripped or stripped.startswith("#"):
            continue
        scheme = urlsplit(stripped).scheme.lower()
        if scheme in {"javascript", "data", "vbscript"}:
            del anchor.attrs["href"]
            continue
        anchor.attrs["href"] = urljoin(base_url, stripped)


def html_to_markdown(html: str, *, base_url: str) -> str:
    """Sanitize HTML/XHTML, extract main content, absolutize links, and render Markdown."""
    soup = BeautifulSoup(html, "html.parser")

    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    for tag in list(soup.find_all(_STRIP_TAGS)):
        if isinstance(tag, Tag):
            tag.decompose()

    # Collect hidden elements before decomposing so tree mutation doesn't skip siblings.
    hidden = [
        tag
        for tag in soup.find_all(True)
        if isinstance(tag, Tag) and tag.attrs is not None and _is_hidden_element(tag)
    ]
    for tag in hidden:
        if tag.parent is not None:
            tag.decompose()

    root = _select_main_root(soup)
    _absolutize_links(root, base_url)

    converter = _SanitizedMarkdownConverter(heading_style="ATX", bullets="-")
    markdown = converter.convert_soup(root)
    return _EXCESS_NEWLINES_RE.sub("\n\n", markdown).strip()


__all__ = ["html_to_markdown"]
