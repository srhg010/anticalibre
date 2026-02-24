"""Cover image validation for EPUB publications.

Checks whether a cover image meets minimum resolution
requirements.  The thresholds follow common e-reader and
storefront guidelines (600 × 800 px minimum) [1]_.

References
----------
.. [1] https://www.w3.org/TR/epub-33/#sec-cover-image
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from PIL import Image


# ── Types ───────────────────────────────────────────────────

class CoverQuality(Enum):
    """Outcome categories for cover validation."""

    MISSING = "missing"
    LOW_RESOLUTION = "low_resolution"
    ACCEPTABLE = "acceptable"


@dataclass
class ValidationResult:
    """Result of a cover image validation.

    Attributes
    ----------
    quality : CoverQuality
        The assessed quality category.
    dimensions : tuple of int, optional
        ``(width, height)`` in pixels, or ``None`` if the image
        could not be read.
    """

    quality: CoverQuality
    dimensions: Optional[tuple[int, int]] = None

    @property
    def is_acceptable(self) -> bool:
        """Whether the cover passes minimum requirements."""
        return self.quality is CoverQuality.ACCEPTABLE


class InvalidImageError(Exception):
    """Raised when an image file cannot be opened or decoded."""


# ── Validator ───────────────────────────────────────────────

# Minimum pixel dimensions expected by major e-reader
# storefronts (Kindle, Apple Books, Kobo).
_MIN_WIDTH = 600
_MIN_HEIGHT = 800


def validate_cover(cover_path: Optional[Path]) -> ValidationResult:
    """Validate a cover image against resolution thresholds.

    Parameters
    ----------
    cover_path : Path or None
        Path to the cover image file.  ``None`` or a
        non-existent path yields ``CoverQuality.MISSING``.

    Returns
    -------
    ValidationResult

    Raises
    ------
    InvalidImageError
        If the file exists but cannot be opened as an image.
    """
    if cover_path is None or not cover_path.exists():
        return ValidationResult(CoverQuality.MISSING)

    try:
        with Image.open(cover_path) as img:
            width, height = img.size
    except Exception as exc:
        raise InvalidImageError(
            f"cannot read image {cover_path}: {exc}"
        ) from exc

    if width < _MIN_WIDTH or height < _MIN_HEIGHT:
        return ValidationResult(CoverQuality.LOW_RESOLUTION, (width, height))

    return ValidationResult(CoverQuality.ACCEPTABLE, (width, height))
