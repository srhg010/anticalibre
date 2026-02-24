"""anticalibre — EPUB conformance repair tool.

Structural overview of the processing pipeline:

::

    +---------------------------------------------------------------+
    |                    EPUB (OCF) Container                       |
    +---------------------------------------------------------------+
    |                     EPUB Publication                          |
    |                                                               |
    |    +-------------------+       +------------------------+     |
    |    | Package Document  |       |   Navigation Document  |     |
    |    +-------------------+       +------------------------+     |
    |                                                               |
    +---------------------------------------------------------------+
    |                   Publication Resources                       |
    |                                                               |
    |    +-------------------+     +----------------------------+   |
    |    | Content document  |     |       Other resources      |   |
    |    |   (XHTML, SVG)    |     |  (CSS, png, mp3, mov, …)  |   |
    |    +-------------------+     +----------------------------+   |
    |                                                               |
    +---------------------------------------------------------------+

Pipeline stages
~~~~~~~~~~~~~~~

I.   Decompress OCF container.
II.  Parse package document (OPF) and content documents (XHTML).
III. Validate cover image resolution.
IV.  Sanitize content: strip junk markup, rejoin hyphenated words,
     segment fused tokens via DP word segmentation.
V.   Repackage into a conformant EPUB archive.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional

from bs4 import Tag

from anticalibre.epub.cover import validate_cover
from anticalibre.epub.extraction import Epub
from anticalibre.epub.parser import (
    find_elements,
    get_attr,
    get_text,
    parse_opf,
    parse_xhtml_file,
    strip_namespaces,
)
from anticalibre.epub.sanitizer import sanitize_xhtml


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anticalibre", description="EPUB conformance repair tool."
    )
    parser.add_argument("input", type=Path, help="path to an .epub file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output path (default: <input>_clean.epub)",
    )
    parser.add_argument("--version", action="version", version="%(prog)s 0.1.0")
    return parser


# ── Pipeline helpers ─────────────────────────────────────────


def _find_opf_path(work_dir: Path) -> Optional[Path]:
    """Parse META-INF/container.xml to locate the OPF."""
    container = work_dir / "META-INF" / "container.xml"
    if not container.exists():
        return None
    soup = parse_xhtml_file(container)
    if soup is None:
        return None
    strip_namespaces(soup)
    rootfile = soup.find("rootfile")
    if not isinstance(rootfile, Tag):
        return None
    full_path = get_attr(rootfile, "full-path")
    if not full_path:
        return None
    return work_dir / full_path


def _find_cover_path(
    opf_soup, opf_dir: Path, manifest_items: dict[str, Tag]
) -> Optional[Path]:
    """Locate the cover image from OPF metadata + manifest."""
    # Strategy 1: manifest item with properties="cover-image"
    for item in manifest_items.values():
        props = get_attr(item, "properties")
        if "cover-image" in props:
            href = get_attr(item, "href")
            if href:
                return opf_dir / href

    # Strategy 2: <meta name="cover" content="item-id"/>
    for meta in find_elements(opf_soup, "meta"):
        if get_attr(meta, "name") == "cover":
            item_id = get_attr(meta, "content")
            if item_id and item_id in manifest_items:
                href = get_attr(manifest_items[item_id], "href")
                if href:
                    return opf_dir / href

    return None


def _collect_content_docs(manifest_items: dict[str, Tag], opf_dir: Path) -> list[Path]:
    """Collect XHTML content document paths from the manifest."""
    docs = []
    for item in manifest_items.values():
        media_type = get_attr(item, "media-type")
        if media_type == "application/xhtml+xml":
            href = get_attr(item, "href")
            if href:
                docs.append(opf_dir / href)
    return docs


# ── Main ────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m anticalibre``."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    input_path: Path = args.input
    if not input_path.exists():
        print(f"error: {input_path} not found", file=sys.stderr)
        return 1

    output_path: Path = args.output or input_path.with_stem(input_path.stem + "_clean")

    # I. Decompress
    print(f"  decompress: {input_path.name}")
    epub = Epub(input_path)
    work_dir = epub.decompress()

    try:
        # II. Parse OPF
        opf_path = _find_opf_path(work_dir)
        if opf_path is None or not opf_path.exists():
            print("error: cannot locate package document", file=sys.stderr)
            return 1

        opf_dir = opf_path.parent
        opf_soup = parse_opf(opf_path)
        if opf_soup is None:
            print("error: cannot parse package document", file=sys.stderr)
            return 1

        strip_namespaces(opf_soup)

        # Build manifest index: item id -> Tag
        manifest_items: dict[str, Tag] = {}
        for item in find_elements(opf_soup, "item"):
            item_id = get_attr(item, "id")
            if item_id:
                manifest_items[item_id] = item

        title = get_text(opf_soup.find("title"))
        creator = get_text(opf_soup.find("creator"))
        print(f"  title: {title}")
        if creator:
            print(f"  creator: {creator}")
        print(f"  manifest: {len(manifest_items)} items")

        # III. Cover validation
        cover_path = _find_cover_path(opf_soup, opf_dir, manifest_items)
        cover_result = validate_cover(cover_path)
        print(f"  cover: {cover_result.quality.value}", end="")
        if cover_result.dimensions:
            w, h = cover_result.dimensions
            print(f" ({w}x{h})")
        else:
            print()

        # IV. Sanitize content documents
        content_docs = _collect_content_docs(manifest_items, opf_dir)
        print(f"  content documents: {len(content_docs)}")

        for doc_path in content_docs:
            if not doc_path.exists():
                print(f"    skip (missing): {doc_path.name}", file=sys.stderr)
                continue

            print(f"    sanitize: {doc_path.name} ", end="", flush=True)
            raw = doc_path.read_text(encoding="utf-8")
            original_len = len(raw)
            cleaned = sanitize_xhtml(raw)
            doc_path.write_text(cleaned, encoding="utf-8")
            delta = original_len - len(cleaned)
            print(f"({original_len:,} -> {len(cleaned):,}, {delta:+,})")

        # V. Repackage
        result = Epub.compress(work_dir, output_path)
        print(f"  output: {result}")

    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
