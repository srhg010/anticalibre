"""Content sanitizer for EPUB XHTML documents.

Repairs common corruption from PDF-to-EPUB conversions:
- Strips semantically meaningless inline markup (<span> tags with
  presentation-only classes).
- Rejoins words broken by PDF line-break hyphenation ("preoccu- pation"
  → "preoccupation").
- Restores missing whitespace after sentence-ending punctuation
  (".The" → ". The").
- Splits fused words using dictionary-based word segmentation
  ("ofseduction" → "of seduction").

Requires: beautifulsoup4, lxml, nltk
NLTK data: nltk.corpus.words (``en`` word list)
"""

from __future__ import annotations

import re
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning
from nltk.corpus import words as nltk_words

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


# ── Dictionary ──────────────────────────────────────────────

_DICTIONARY: set[str] = set()
_MAX_WORD_LEN: int = 0

# High-frequency English words.  Used by the DP segmenter to
# prefer "of the" over "oft he" when both are valid splits.
_COMMON_WORDS: set[str] = {
    "the",
    "of",
    "and",
    "to",
    "in",
    "is",
    "it",
    "that",
    "was",
    "for",
    "on",
    "are",
    "with",
    "as",
    "at",
    "be",
    "this",
    "have",
    "from",
    "or",
    "an",
    "by",
    "not",
    "but",
    "what",
    "all",
    "were",
    "when",
    "we",
    "there",
    "can",
    "been",
    "has",
    "her",
    "one",
    "our",
    "will",
    "other",
    "about",
    "out",
    "its",
    "his",
    "he",
    "she",
    "they",
    "had",
    "which",
    "their",
    "if",
    "do",
    "no",
    "my",
    "up",
    "so",
    "would",
    "than",
    "them",
    "each",
    "him",
    "these",
    "more",
    "some",
    "could",
    "into",
    "who",
    "may",
    "only",
    "over",
    "such",
    "after",
    "also",
    "any",
    "new",
    "very",
    "where",
    "how",
    "just",
    "most",
    "own",
    "too",
    "did",
    "then",
    "same",
    "must",
    "said",
    "does",
    "here",
    "between",
    "under",
    "never",
    "those",
    "while",
    "still",
    "every",
    "through",
    "being",
    "both",
    "because",
    "even",
    "before",
    "should",
    "against",
    "since",
    "without",
    "within",
    "always",
    "world",
    "nothing",
    "nature",
    "order",
    "signs",
    "itself",
    "woman",
    "power",
    "desire",
    "form",
    "production",
    "real",
    "sex",
    "sexual",
}


def load_dictionary() -> None:
    """Build the word set from NLTK and system dictionaries.

    The NLTK ``words`` corpus provides broad coverage (~235k lemmas).
    The system word list (``/usr/share/dict/words``) adds inflected
    forms (plurals, past tenses, etc.) that NLTK omits.  Both are
    supplemented with British spellings and domain vocabulary.
    """
    global _DICTIONARY, _MAX_WORD_LEN

    # Source 1: NLTK words corpus (~235 000 lemmas)
    _DICTIONARY = {w.lower() for w in nltk_words.words() if len(w) >= 2}

    # Source 2: system word list (inflected forms)
    _SYSTEM_DICT = Path("/usr/share/dict/words")
    if _SYSTEM_DICT.exists():
        text = _SYSTEM_DICT.read_text(encoding="utf-8", errors="ignore")
        _DICTIONARY |= {w.lower() for w in text.strip().splitlines() if len(w) >= 2}

    # Essential short words
    _DICTIONARY |= {
        "a",
        "i",
        "is",
        "it",
        "of",
        "or",
        "to",
        "in",
        "on",
        "no",
        "an",
        "as",
        "at",
        "be",
        "by",
        "do",
        "go",
        "he",
        "if",
        "me",
        "my",
        "so",
        "up",
        "us",
        "we",
        "am",
        "ox",
    }
    # Remove stray single letters that fragment the segmenter
    _DICTIONARY -= set("bcdefghjklmnopqrstuvwxyz")

    # British spellings (Baudrillard is translated British English)
    _DICTIONARY |= {
        "valour",
        "honour",
        "behaviour",
        "colour",
        "favour",
        "labour",
        "neighbour",
        "rumour",
        "savour",
        "humour",
        "tumour",
        "vigour",
        "analyse",
        "catalyse",
        "paralyse",
        "defence",
        "offence",
        "licence",
        "practise",
        "centre",
        "fibre",
        "litre",
        "metre",
        "theatre",
        "sombre",
        "lustre",
        "recognise",
        "realise",
        "organisation",
        "civilisation",
        "focussed",
        "modelling",
        "travelling",
        "cancelled",
        "counsellor",
        "grey",
    }

    # Domain-specific: philosophical / psychoanalytic vocabulary
    _DICTIONARY |= {
        "axiomatics",
        "libidinal",
        "eroticization",
        "feminization",
        "polyvalence",
        "diffractions",
        "psychoanalysis",
        "diacritical",
        "subliminal",
        "liminal",
    }

    _MAX_WORD_LEN = max(len(w) for w in _DICTIONARY)


# Lazy initialization guard: ensures the
# dictionary loads on first use rather
# than at import time.
def _ensure_dict() -> None:
    if not _DICTIONARY:
        load_dictionary()


# ── Word Segmentation ──────────────────────────────────────

"""
Find a partition into contiguous substrings such that
every substring is a dictionary word.
"""


# @lru_cache mempoises results so repeated tokens
# (common in a book-length file) aren't re-segmented
@lru_cache(maxsize=8192)
def _segment_dp(text: str) -> Optional[tuple[str, ...]]:
    """Dynamic-programming word segmentation.

    Finds the segmentation of *text* into dictionary words that
    maximises, in lexicographic order:

    1. ``-|segments|``  (fewest words first),
    2. number of *common* English words used,
    3. length of the shortest word in the split.

    Returns ``None`` when no complete covering exists.
    """
    n = len(text)
    if n == 0:
        return ()

    # dp[i] = (neg_segments, common_count, min_word_len, segmentation)
    dp: list[Optional[tuple[int, int, int, tuple[str, ...]]]] = [None] * (n + 1)
    dp[0] = (0, 0, 999, ())

    for i in range(1, n + 1):
        best: Optional[tuple[int, int, int, tuple[str, ...]]] = None
        for length in range(1, min(i, _MAX_WORD_LEN) + 1):
            j = i - length
            if dp[j] is None:
                continue
            word = text[j:i]
            if word in _DICTIONARY:
                pn, pc, pm, ps = dp[j]
                sn = pn - 1
                sc = pc + (1 if word in _COMMON_WORDS else 0)
                sm = min(pm, length)
                score = (sn, sc, sm)
                candidate = (sn, sc, sm, ps + (word,))
                if best is None or score > (best[0], best[1], best[2]):
                    best = candidate
        dp[i] = best

    if dp[n] is None:
        return None
    return dp[n][3]


# Public wrapper. Lowercases for lookup, calls the DP, then
# reconstructs the original casing by slicing back into the
# input string at the same positions.
def segment_words(fused: str) -> str:
    """Split a fused token into space-separated words.

    If segmentation fails (not all characters covered by dictionary
    words), returns the original string unchanged.
    """
    _ensure_dict()
    lower = fused.lower()
    result = _segment_dp(lower)
    if result is None:
        return fused

    # Restore original casing by walking through the fused string
    out: list[str] = []
    pos = 0
    for word in result:
        original_case = fused[pos : pos + len(word)]
        out.append(original_case)
        pos += len(word)
    return " ".join(out)


# ── Text-level Repairs ──────────────────────────────────────

# PDF line-break hyphenation: "preoccu- pation", "sex- ual"
_RE_HYPHEN_BREAK = re.compile(r"(\w+)-\s+(\w+)")

# Missing space after sentence punctuation: ".The", ":there"
_RE_PUNCT_NOSPACE = re.compile(
    r"(?<=[.!?])(?=[A-Z])"
    r"|(?<=[;:,])(?=[a-zA-Z])"
)

# Fused lowercase runs (>= 6 chars) that likely need splitting
_RE_FUSED_LOWER = re.compile(r"\b([a-z]{6,})\b")

# Capitalised fused words: "Weare", "Itwas"
_RE_FUSED_CAP = re.compile(r"\b([A-Z][a-z]{3,})\b")

# Mixed-case boundary: lowercase immediately before uppercase
_RE_CASE_BOUNDARY = re.compile(r"([a-z])([A-Z])")

# Non-breaking-space encoding artefacts
_RE_NBSP = re.compile(r"\u00c2[\xa0\u00a0]|[\xa0\u00a0]")


def _rejoin_hyphens(text: str) -> str:
    """Rejoin words broken across lines by PDF hyphenation.

    Handles fused context on both sides of the hyphen:
    ``thispreoccu- pation`` -> ``thispreoccupation`` and
    ``express- lyfatal`` -> ``expresslyfatal``.
    """
    _ensure_dict()

    def _try_rejoin(m: re.Match) -> str:
        prefix, suffix = m.group(1), m.group(2)
        for k in range(len(prefix)):
            tail = prefix[k:]
            for j in range(len(suffix), 0, -1):
                candidate = tail + suffix[:j]
                if candidate.lower() in _DICTIONARY:
                    return prefix[:k] + candidate + suffix[j:]
        return m.group(0)

    return _RE_HYPHEN_BREAK.sub(_try_rejoin, text)


def _fix_punctuation_spacing(text: str) -> str:
    """Insert space after punctuation when missing."""
    return _RE_PUNCT_NOSPACE.sub(" ", text)


def _split_fused_lower(text: str) -> str:
    """Attempt to split fused lowercase word runs."""
    _ensure_dict()

    def _try(m: re.Match) -> str:
        token = m.group(1)
        if token.lower() in _DICTIONARY:
            return token
        return segment_words(token)

    return _RE_FUSED_LOWER.sub(_try, text)


def _split_fused_cap(text: str) -> str:
    """Split capitalised fused words: ``Weare`` -> ``We are``."""
    _ensure_dict()

    def _try(m: re.Match) -> str:
        token = m.group(1)
        if token.lower() in _DICTIONARY:
            return token
        result = segment_words(token)
        if result != token:
            parts = result.split()
            parts[0] = parts[0].capitalize()
            return " ".join(parts)
        return token

    return _RE_FUSED_CAP.sub(_try, text)


def _clean_nbsp(text: str) -> str:
    """Remove non-breaking-space encoding artefacts."""
    return _RE_NBSP.sub(" ", text)


def repair_text(text: str) -> str:
    """Apply all text-level repairs to a string."""
    text = _clean_nbsp(text)
    text = _rejoin_hyphens(text)
    text = _fix_punctuation_spacing(text)
    text = _RE_CASE_BOUNDARY.sub(r"\1 \2", text)
    text = _split_fused_lower(text)
    text = _split_fused_cap(text)
    text = re.sub(r"  +", " ", text)
    return text.strip()


# ── HTML-level Repairs ──────────────────────────────────────

# Span classes that carry no semantic meaning (purely presentational
# artefacts from PDF conversion).
_JUNK_SPAN_CLASSES = {f"c{n}" for n in range(1, 13)}


def _is_junk_span(tag: Tag) -> bool:
    """Check if a <span> is a meaningless presentation artefact."""
    if tag.name != "span":
        return False
    classes = set(tag.get("class", []))
    return bool(classes) and classes.issubset(_JUNK_SPAN_CLASSES)


def strip_junk_spans(soup: BeautifulSoup) -> None:
    """Unwrap all presentation-only <span> tags, preserving text."""
    for span in soup.find_all("span"):
        if _is_junk_span(span):
            span.unwrap()


def _strip_empty_paragraphs(soup: BeautifulSoup) -> None:
    """Remove <p> elements that contain only whitespace / NBSP."""
    for p in soup.find_all("p"):
        if not _RE_NBSP.sub("", p.get_text()).strip():
            p.decompose()


def _repair_paragraphs(soup: BeautifulSoup) -> None:
    """Apply text-level repairs at the paragraph level.

    After span unwrapping, adjacent ``NavigableString`` nodes are
    *not* merged by BeautifulSoup.  Operating on individual nodes
    would miss cross-node patterns (``express- `` + ``lyfatal``).
    We therefore extract each paragraph's full text, repair it,
    and replace the paragraph's content wholesale.
    """
    for p in soup.find_all("p"):
        has_complex_children = any(
            isinstance(child, Tag) and child.name not in ("span", "br")
            for child in p.descendants
            if isinstance(child, Tag)
        )
        if has_complex_children:
            continue

        original = p.get_text()
        repaired = repair_text(original)
        if repaired != original and repaired:
            p.clear()
            p.append(NavigableString(repaired))


# ── Public API ──────────────────────────────────────────────


def sanitize_xhtml(xhtml_content: str) -> str:
    """Sanitize an XHTML content document.

    Parameters
    ----------
    xhtml_content : str
        Raw XHTML content from an EPUB content document.

    Returns
    -------
    str
        Cleaned XHTML with presentational spans removed, text
        repaired, and whitespace normalised.
    """
    _ensure_dict()
    soup = BeautifulSoup(xhtml_content, "lxml")

    # Phase 1: structural cleanup
    strip_junk_spans(soup)
    _strip_empty_paragraphs(soup)

    # Phase 2: text-level repairs
    _repair_paragraphs(soup)

    return str(soup)


def sanitize_file(input_path: Path, output_path: Optional[Path] = None) -> Path:
    """Sanitize an XHTML file on disk.

    Parameters
    ----------
    input_path : Path
        Path to the corrupted XHTML file.
    output_path : Path, optional
        Where to write the cleaned file.  Defaults to
        ``<stem>_clean<suffix>`` beside the input.

    Returns
    -------
    Path
        Path to the written output file.
    """
    if output_path is None:
        output_path = input_path.with_stem(input_path.stem + "_clean")

    content = input_path.read_text(encoding="utf-8")
    cleaned = sanitize_xhtml(content)
    output_path.write_text(cleaned, encoding="utf-8")
    return output_path
