"""Citation parsing, validation and renumbering.

Handles [1], [1, 3], [1][3], Eastern-digit markers [١] and the Arabic comma. Citations that
point outside the provided context are dropped and reported; the rest are renumbered in
order of first appearance so the answer always cites [1], [2], ... contiguously.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..text.analyzer import analyze

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)
CITE_RE = re.compile(r"\[\s*([0-9\u0660-\u0669\u06F0-\u06F9]+(?:\s*[,\u060C]\s*[0-9\u0660-\u0669\u06F0-\u06F9]+)*)\s*\]")
_SENT_RE = re.compile(r"(?<=[.!?\u061F])\s+|\n+")


def _ids(group: str) -> list[int]:
    return [int(x) for x in re.split(r"[,\u060C]", group.translate(_DIGITS)) if x.strip()]


@dataclass
class ParsedAnswer:
    text: str                      # answer with renumbered markers
    used: list[int]                # original 1-based context ids, in new citation order
    invalid: list[int]             # ids that did not exist in the context
    sentence_cites: list[tuple[str, list[int]]]  # (sentence without markers, NEW ids)


def parse_citations(answer: str, n_contexts: int) -> ParsedAnswer:
    order: list[int] = []
    invalid: list[int] = []

    def renumber(match: re.Match) -> str:
        new = []
        for i in _ids(match.group(1)):
            if not 1 <= i <= n_contexts:
                invalid.append(i)
                continue
            if i not in order:
                order.append(i)
            new.append(order.index(i) + 1)
        return "".join(f"[{n}]" for n in dict.fromkeys(new))

    text = CITE_RE.sub(renumber, answer)
    text = re.sub(r"\s+([.!?\u061F\u060C,])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()
    sentence_cites = []
    # "...hours. [1]" -> "...hours [1]." so a trailing marker stays with its sentence
    attached = re.sub(r"([.!?\u061F])\s*((?:\[\d+\]\s*)+)", lambda m: " " + m.group(2).strip() + m.group(1) + " ", text)
    for sent in _SENT_RE.split(attached):
        ids = [int(x) for g in CITE_RE.findall(sent) for x in _ids(g)]
        clean = CITE_RE.sub("", sent).strip()
        if clean:
            sentence_cites.append((clean, ids))
    return ParsedAnswer(text=text, used=order, invalid=sorted(set(invalid)), sentence_cites=sentence_cites)


def supporting_snippet(chunk_text: str, claims: list[str], max_chars: int = 240) -> str:
    """The chunk sentence that best supports the claims citing it."""
    wanted = set()
    for c in claims:
        wanted |= set(analyze(c).stems)
    best, best_score = "", -1
    for sent in _SENT_RE.split(chunk_text):
        score = len(wanted & set(analyze(sent).stems))
        if score > best_score:
            best, best_score = sent.strip(), score
    best = best or chunk_text
    return best if len(best) <= max_chars else best[:max_chars].rsplit(" ", 1)[0] + "…"


def strip_markers(text: str) -> str:
    """Remove citation markers only; the text itself is kept exactly (no normalization)."""
    return re.sub(r"\s+([.!?\u061F\u060C,])", r"\1", re.sub(r"\s{2,}", " ", CITE_RE.sub("", text))).strip()
