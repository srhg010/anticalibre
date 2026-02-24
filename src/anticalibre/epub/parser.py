"""XHTML and OPF document parsing for EPUB content.

Provides encoding detection, safe XHTML parsing with namespace
handling, and package-document (OPF) extraction.  Designed around
the observation that real-world EPUBs routinely violate the XML
well-formedness constraints that the specification demands, so
every entry point degrades gracefully through parser fallback
chains.

Requires: beautifulsoup4, lxml
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup, Tag


# ── Encoding Detection ──────────────────────────────────────

# BOM signatures, checked in order of specificity.
_BOM_TABLE: tuple[tuple[bytes, str], ...] = (
    (b"\xef\xbb\xbf", "utf-8-sig"),
    (b"\xff\xfe",      "utf-16-le"),
    (b"\xfe\xff",      "utf-16-be"),
)

_RE_XML_ENCODING = re.compile(
    r'encoding\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE
)


def detect_encoding(raw: bytes) -> str:
    """Detect character encoding from BOM or XML declaration.

    Parameters
    ----------
    raw : bytes
        The first few hundred bytes of an XML/XHTML document.

    Returns
    -------
    str
        A Python codec name.  Defaults to ``utf-8``.
    """
    for signature, codec in _BOM_TABLE:
        if raw.startswith(signature):
            return codec

    header = raw[:200].decode("ascii", errors="ignore")
    m = _RE_XML_ENCODING.search(header)
    if m:
        return m.group(1)

    return "utf-8"


# ── Self-closing Tag Repair ─────────────────────────────────

_VOID_ELEMENTS = frozenset(
    {"br", "hr", "img", "meta", "link", "input", "area", "base", "col"}
)


def _fix_self_closing_tags(content: str) -> str:
    """Ensure void elements use XHTML self-closing syntax.

    Converts ``<br>`` to ``<br/>`` and similar, which prevents
    lxml's XML parser from rejecting otherwise well-formed
    documents.
    """
    for tag in _VOID_ELEMENTS:
        pattern = rf"<{tag}(\s[^>]*)?(?<!/)\s*>"
        content = re.sub(pattern, rf"<{tag}\1/>", content, flags=re.IGNORECASE)
    return content


# ── XHTML Parsing ───────────────────────────────────────────

def parse_xhtml(content: str) -> Optional[BeautifulSoup]:
    """Parse XHTML content with fallback chain.

    Tries, in order: ``lxml-xml`` (strict XML), ``lxml`` (lenient
    HTML), ``html.parser`` (stdlib fallback).  Returns ``None``
    only if all three fail.

    Parameters
    ----------
    content : str
        Decoded XHTML document text.

    Returns
    -------
    BeautifulSoup or None
    """
    # Strip DOCTYPE — some converters emit DTDs that trigger
    # network fetches in strict XML mode.
    cleaned = re.sub(
        r"<!DOCTYPE[^>]*>", "", content, flags=re.IGNORECASE | re.DOTALL
    )
    cleaned = _fix_self_closing_tags(cleaned)

    for parser in ("lxml-xml", "lxml", "html.parser"):
        try:
            soup = BeautifulSoup(cleaned, parser)
            if soup and soup.find():
                return soup
        except Exception:  # noqa: BLE001
            continue

    return None


def parse_xhtml_file(filepath: Path) -> Optional[BeautifulSoup]:
    """Read and parse an XHTML file from disk.

    Detects encoding from BOM / XML declaration, then delegates
    to :func:`parse_xhtml`.

    Parameters
    ----------
    filepath : Path
        Path to an ``.xhtml`` or ``.html`` file.

    Returns
    -------
    BeautifulSoup or None
    """
    raw = filepath.read_bytes()
    encoding = detect_encoding(raw)
    content = raw.decode(encoding)
    return parse_xhtml(content)


# ── Namespace Helpers ───────────────────────────────────────

_XHTML_NS = "http://www.w3.org/1999/xhtml"


def strip_namespaces(soup: BeautifulSoup) -> BeautifulSoup:
    """Remove namespace prefixes from all tags and attributes.

    Mutates *soup* in place for convenience, but also returns it.
    Useful when downstream code expects bare tag names like
    ``metadata`` rather than ``{http://...}metadata``.
    """
    for el in soup.find_all():
        if isinstance(el, Tag):
            if ":" in el.name:
                el.name = el.name.split(":")[-1]
            el.attrs = {
                (k.split(":")[-1] if ":" in k else k): v
                for k, v in el.attrs.items()
            }
    return soup


def find_elements(
    soup: BeautifulSoup, tag: str, **kwargs: object
) -> list[Tag]:
    """Find elements with namespace-aware fallback.

    Tries direct search first, then namespaced variants, then
    suffix matching.  Returns an empty list on total failure.
    """
    # Direct
    results = soup.find_all(tag, **kwargs)
    if results:
        return results

    # With XHTML namespace
    ns_tag = f"{{{_XHTML_NS}}}{tag}"
    results = soup.find_all(ns_tag, **kwargs)
    if results:
        return results

    # Suffix match (handles arbitrary namespace prefixes)
    results = soup.find_all(
        lambda t: isinstance(t, Tag) and t.name.endswith(tag), **kwargs
    )
    return results


# ── Safe Attribute Access ───────────────────────────────────

def get_text(element: Optional[Tag], default: str = "") -> str:
    """Extract text content from an element, or *default*."""
    if element is None:
        return default
    try:
        return element.get_text(strip=True)
    except Exception:  # noqa: BLE001
        return str(element.string or "").strip() or default


def get_attr(element: Optional[Tag], attr: str, default: str = "") -> str:
    """Get an attribute value, ignoring namespace prefixes."""
    if element is None:
        return default

    if attr in element.attrs:
        return element.attrs[attr]

    # Try stripping namespace prefix
    for key, value in element.attrs.items():
        if ":" in key and key.split(":")[-1] == attr:
            return value

    return default


# ── OPF Parsing ─────────────────────────────────────────────

def parse_opf(opf_path: Path) -> Optional[BeautifulSoup]:
    """Parse an OPF package document.

    Unlike XHTML content documents, the OPF is pure XML where
    ``<meta>`` elements carry text content — they are *not* HTML
    void elements.  Applying :func:`_fix_self_closing_tags` would
    corrupt them, so this function parses without that step.

    Parameters
    ----------
    opf_path : Path
        Path to the ``.opf`` file.

    Returns
    -------
    BeautifulSoup or None
    """
    raw = opf_path.read_bytes()
    encoding = detect_encoding(raw)
    content = raw.decode(encoding)

    # Strip DOCTYPE but do NOT fix self-closing tags —
    # OPF <meta> has content, unlike HTML <meta>.
    cleaned = re.sub(
        r"<!DOCTYPE[^>]*>", "", content, flags=re.IGNORECASE | re.DOTALL
    )

    for parser in ("lxml-xml", "lxml", "html.parser"):
        try:
            soup = BeautifulSoup(cleaned, parser)
            if soup and soup.find():
                return soup
        except Exception:  # noqa: BLE001
            continue

    return None
