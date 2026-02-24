"""EPUB 3.3 package-document specification as data structures.

Encodes the element definitions, attribute requirements, and
content models from the EPUB 3.3 specification [1]_ as typed
Python objects.  Used by the validation pipeline to check OPF
documents against the normative schema.

The companion file ``specifications.toml`` contains the same
information in a serialisation-friendly format.

References
----------
.. [1] https://www.w3.org/TR/epub-33/#sec-package-doc
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import tomllib


# ── TOML Loader ─────────────────────────────────────────────

_SPEC_TOML = Path(__file__).with_name("specifications.toml")


def load_spec(path: Path = _SPEC_TOML) -> dict[str, Any]:
    """Load the specification TOML into a dictionary.

    Parameters
    ----------
    path : Path
        Path to the TOML file.  Defaults to the sibling
        ``specifications.toml``.

    Returns
    -------
    dict
        Parsed specification data.
    """
    with path.open("rb") as f:
        return tomllib.load(f)


# ── Dublin Core elements ────────────────────────────────────

type DublinCoreElement = Literal[
    "dc:contributor",
    "dc:coverage",
    "dc:creator",
    "dc:date",
    "dc:description",
    "dc:format",
    "dc:publisher",
    "dc:relation",
    "dc:rights",
    "dc:source",
    "dc:subject",
    "dc:type",
]

# Required Dublin Core elements (must appear at least once).
DC_REQUIRED: frozenset[str] = frozenset({
    "dc:identifier",
    "dc:title",
    "dc:language",
})

# Dublin Core namespace URI.
DC_NAMESPACE = "http://purl.org/dc/elements/1.1/"


# ── Package element ─────────────────────────────────────────

PACKAGE_REQUIRED_ATTRS: frozenset[str] = frozenset({
    "unique-identifier",
    "version",
})

PACKAGE_OPTIONAL_ATTRS: frozenset[str] = frozenset({
    "dir",
    "id",
    "prefix",
    "xml:lang",
})

# The four required children of <package>, in document order.
PACKAGE_CHILDREN: tuple[str, ...] = (
    "metadata",
    "manifest",
    "spine",
)

# Optional children.
PACKAGE_OPTIONAL_CHILDREN: tuple[str, ...] = (
    "guide",
    "collection",
)
