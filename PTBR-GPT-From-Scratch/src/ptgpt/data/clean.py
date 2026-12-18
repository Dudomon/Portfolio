"""Text cleaning, filtering and deduplication rules for Wikipedia articles.

Every rule is a small pure function so it can be unit-tested and reported on:
the prepare step counts how many documents each rule removed.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

# Trailing sections that carry almost no natural prose (link lists, citations).
# Everything from the first of these headings to the end of the article is cut.
TRAILING_SECTIONS = (
    "Referências",
    "Ligações externas",
    "Ver também",
    "Bibliografia",
    "Notas",
    "Leitura adicional",
    "Fontes",
)
_TRAILING_RE = re.compile(
    r"^\s*(?:" + "|".join(re.escape(s) for s in TRAILING_SECTIONS) + r")\s*$",
    re.MULTILINE,
)
_MANY_NEWLINES = re.compile(r"\n{3,}")
_SPACES = re.compile(r"[ \t\u00a0]+")
_DISAMBIGUATION = re.compile(r"\(desambiguação\)\s*$", re.IGNORECASE)

MIN_CHARS = 200


def normalize(text: str) -> str:
    """Unicode NFC, unified whitespace, at most one blank line between paragraphs."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def cut_trailing_sections(text: str) -> str:
    """Drop reference / external-link sections at the end of an article."""
    match = _TRAILING_RE.search(text)
    return text[: match.start()].rstrip() if match else text


_SENTENCE_END = tuple('.!?:;)"\u00bb\u201d')
MAX_TAIL_LINE = 100


def strip_trailing_fragments(text: str) -> str:
    """Remove trailing short lines that are not sentences.

    The dump appends category names ("Municipios da Espanha por nome") and
    leaves empty section headings at the end of many articles. Such lines are
    short and lack sentence-final punctuation; real prose lines are kept.
    """
    lines = text.split("\n")
    while lines:
        last = lines[-1].strip()
        if not last or (len(last) < MAX_TAIL_LINE and not last.endswith(_SENTENCE_END)):
            lines.pop()
        else:
            break
    return "\n".join(lines)


def is_disambiguation(title: str) -> bool:
    return bool(_DISAMBIGUATION.search(title or ""))


def content_hash(text: str) -> str:
    """Hash used for exact deduplication (case- and whitespace-insensitive)."""
    key = " ".join(text.lower().split())
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def split_bucket(title: str, buckets: int = 1000) -> int:
    """Stable bucket for train/validation splitting, keyed on the article title.

    Splitting by document (never by position inside a document) keeps any
    article entirely on one side, so validation text is never seen in training.
    """
    digest = hashlib.sha1((title or "").encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % buckets


def clean_article(title: str, text: str) -> tuple[str | None, str]:
    """Return (cleaned_text, reason). cleaned_text is None when the article is dropped."""
    if is_disambiguation(title):
        return None, "disambiguation"
    text = strip_trailing_fragments(cut_trailing_sections(normalize(text)))
    if len(text) < MIN_CHARS:
        return None, "too_short"
    return text, "kept"
