"""Primitives from the WHATWG Infra Standard.

Implements the foundational data types that the WHATWG
specifications build upon: code points, code-point ranges,
bytes, and byte sequences [1]_.

Only the subset needed by anticalibre is implemented here.

References
----------
.. [1] https://infra.spec.whatwg.org/#primitive-data-types
"""

from __future__ import annotations

import unicodedata
from typing import Literal


# ── Code Points ─────────────────────────────────────────────

# Named ranges from the Infra specification § 4.5.
_RANGES: dict[str, tuple[int, int]] = {
    "ascii":              (0x0000, 0x007F),
    "ascii_tab_newline":  (0x0009, 0x000D),   # tab, LF, CR (sparse)
    "ascii_whitespace":   (0x0009, 0x0020),   # tab, LF, FF, CR, space (sparse)
    "c0_control":         (0x0000, 0x001F),
    "control":            (0x007F, 0x009F),   # second block
    "ascii_digit":        (0x0030, 0x0039),
    "ascii_upper_alpha":  (0x0041, 0x005A),
    "ascii_lower_alpha":  (0x0061, 0x007A),
    "surrogate_leading":  (0xD800, 0xDBFF),
    "surrogate_trailing": (0xDC00, 0xDFFF),
}

# Exact code-point sets for the sparse ranges.
ASCII_TAB_OR_NEWLINE = frozenset({0x0009, 0x000A, 0x000D})
ASCII_WHITESPACE = frozenset({0x0009, 0x000A, 0x000C, 0x000D, 0x0020})


class CodePoint:
    """A single Unicode code point.

    Accepts either the ``U+`` notation string or a plain integer.

    Parameters
    ----------
    value : str or int
        ``"U+0041"`` or ``65``.

    Examples
    --------
    >>> cp = CodePoint("U+0041")
    >>> cp.char
    'A'
    >>> cp.notation
    'U+0041'
    """

    __slots__ = ("value",)

    def __init__(self, value: str | int) -> None:
        if isinstance(value, str):
            self.value = int(value.replace("U+", ""), 16)
        else:
            self.value = value

    # ── Properties ──────────────────────────────────────────

    @property
    def notation(self) -> str:
        """``U+`` notation, e.g. ``U+0041``."""
        return f"U+{self.value:04X}"

    @property
    def char(self) -> str:
        """The character this code point represents."""
        return chr(self.value)

    @property
    def category(self) -> str:
        """Unicode general category (e.g. ``Lu``, ``Nd``)."""
        return unicodedata.category(self.char)

    @property
    def name(self) -> str:
        """Unicode character name, or empty string."""
        try:
            return unicodedata.name(self.char)
        except ValueError:
            return ""

    # ── Range tests (Infra § 4.5) ──────────────────────────

    @property
    def is_ascii(self) -> bool:
        return self.value <= 0x007F

    @property
    def is_ascii_digit(self) -> bool:
        return 0x0030 <= self.value <= 0x0039

    @property
    def is_ascii_alpha(self) -> bool:
        return (
            0x0041 <= self.value <= 0x005A
            or 0x0061 <= self.value <= 0x007A
        )

    @property
    def is_ascii_alphanumeric(self) -> bool:
        return self.is_ascii_digit or self.is_ascii_alpha

    @property
    def is_surrogate(self) -> bool:
        return 0xD800 <= self.value <= 0xDFFF

    @property
    def is_scalar_value(self) -> bool:
        """A scalar value is any code point that is not a surrogate."""
        return not self.is_surrogate

    @property
    def is_noncharacter(self) -> bool:
        return (
            0xFDD0 <= self.value <= 0xFDEF
            or (self.value & 0xFFFE) == 0xFFFE and self.value <= 0x10FFFF
        )

    # ── Dunder ──────────────────────────────────────────────

    def __repr__(self) -> str:
        return f"CodePoint({self.notation})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, CodePoint):
            return self.value == other.value
        if isinstance(other, int):
            return self.value == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.value)


# ── ASCII Strings ───────────────────────────────────────────

AsciiString = str
"""Type alias.  An ASCII string is a string whose code points
are all in the range U+0000 to U+007F, inclusive."""


def is_ascii_string(s: str) -> bool:
    """Check whether every character is an ASCII code point."""
    return all(ord(c) <= 0x7F for c in s)
