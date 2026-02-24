"""EPUB archive extraction and repackaging.

An EPUB file is an OCF (Open Container Format) container — a ZIP
archive with a mandated internal layout.  This module handles
decompression into a working directory and recompression back
into a conformant ``.epub`` file.

The ``mimetype`` entry must be the first file in the archive, stored
uncompressed (no deflation), with no extra-field bytes.  This is a
hard requirement of the OCF specification [1]_.

References
----------
.. [1] https://www.w3.org/TR/epub-33/#sec-zip-container-mime
"""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ── Constants ───────────────────────────────────────────────

_MIMETYPE_CONTENT = "application/epub+zip"


# ── Epub dataclass ──────────────────────────────────────────

@dataclass
class Epub:
    """Handle to an EPUB file on disk.

    Parameters
    ----------
    path : Path
        Path to an ``.epub`` file.  Validated at construction.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If *path* does not have an ``.epub`` suffix.
    """

    path: Path
    _zip: Optional[zipfile.ZipFile] = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        if self.path.suffix.lower() != ".epub":
            raise ValueError(f"not an EPUB file: {self.path.name}")

    # ── Inspection ──────────────────────────────────────────

    def namelist(self) -> list[str]:
        """Return the list of entry names inside the archive."""
        with zipfile.ZipFile(self.path, "r") as zf:
            return zf.namelist()

    # ── Decompression ───────────────────────────────────────

    def decompress(self, output_dir: Optional[Path] = None) -> Path:
        """Extract the archive contents into a directory.

        Parameters
        ----------
        output_dir : Path, optional
            Target directory.  Defaults to a sibling directory
            named after the file stem.  If *output_dir* already
            exists, it is backed up with a ``.bak`` suffix.

        Returns
        -------
        Path
            The directory containing the extracted files.
        """
        if output_dir is None:
            output_dir = self.path.with_suffix("")

        if output_dir.exists():
            backup = output_dir.with_suffix(".bak")
            if backup.exists():
                shutil.rmtree(backup)
            output_dir.rename(backup)

        output_dir.mkdir(parents=True)

        with zipfile.ZipFile(self.path, "r") as zf:
            zf.extractall(output_dir)

        return output_dir

    # ── Recompression ───────────────────────────────────────

    @staticmethod
    def compress(source_dir: Path, output_path: Optional[Path] = None) -> Path:
        """Repackage a directory as a conformant EPUB archive.

        The ``mimetype`` file is written first, stored without
        compression and without extra-field bytes, per the OCF
        specification.

        Parameters
        ----------
        source_dir : Path
            Root directory of the unpacked EPUB.
        output_path : Path, optional
            Where to write the ``.epub`` file.  Defaults to
            ``<source_dir>.epub``.

        Returns
        -------
        Path
            Path to the written EPUB file.

        Raises
        ------
        FileNotFoundError
            If *source_dir* has no ``mimetype`` file.
        """
        if output_path is None:
            output_path = source_dir.with_suffix(".epub")

        mimetype_path = source_dir / "mimetype"
        if not mimetype_path.exists():
            raise FileNotFoundError(
                f"mimetype file missing from {source_dir}"
            )

        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
            # mimetype must be first, stored uncompressed, no extra field
            zf.write(
                mimetype_path,
                arcname="mimetype",
                compress_type=zipfile.ZIP_STORED,
            )

            for file_path in sorted(source_dir.rglob("*")):
                if file_path.is_dir():
                    continue
                arcname = file_path.relative_to(source_dir).as_posix()
                if arcname == "mimetype":
                    continue  # already written
                zf.write(file_path, arcname=arcname)

        return output_path
