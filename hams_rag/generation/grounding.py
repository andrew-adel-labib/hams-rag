"""Deterministic grounding checks (no model needed): numbers, language, untranslated text.

They run on every answer at serving time (flags in the payload) and again in evaluation,
complementing the LLM-judge metrics with checks that cannot hallucinate themselves.
"""
from __future__ import annotations

import re

from ..text.normalize import normalize_for_search
from .citations import CITE_RE

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_AR_WORD = re.compile(r"[\u0621-\u064A\u0671-\u06D3]+")
_LAT_WORD = re.compile(r"[A-Za-z][A-Za-z\-]+")


def extract_numbers(text: str) -> set[str]:
    """Numbers in canonical form: Western digits, no thousands separators, no trailing .0"""
    norm = normalize_for_search(CITE_RE.sub(" ", text))
    out = set()
    for n in _NUM_RE.findall(norm):
        out.add(n.removesuffix(".0"))
    return out


def unsupported_numbers(answer: str, sources: list[str]) -> list[str]:
    available = set()
    for s in sources:
        available |= extract_numbers(s)
    return sorted(extract_numbers(answer) - available)


def answer_language(answer: str, sources: list[str] | None = None) -> tuple[str, float]:
    """Script ratio of the answer, ignoring Latin tokens copied from sources (codes, brands)."""
    text = CITE_RE.sub(" ", answer)
    source_latin = set()
    for s in sources or []:
        source_latin |= {w.lower() for w in _LAT_WORD.findall(s)}
    ar = len(_AR_WORD.findall(text))
    lat = [w for w in _LAT_WORD.findall(text) if w.lower() not in source_latin or ar == 0]
    total = ar + len(lat)
    if total == 0:
        return "unknown", 0.0
    ratio = ar / total
    return ("ar" if ratio >= 0.5 else "en"), round(ratio, 3)


def language_drift(answer: str, expected: str, sources: list[str] | None = None) -> bool:
    lang, _ = answer_language(answer, sources)
    return lang not in ("unknown", expected)


def untranslated_terms(answer: str, expected: str, sources: list[str]) -> list[str]:
    """Words in the other script that are not copied from the sources (e.g. stray English)."""
    src = " ".join(sources).lower()
    text = CITE_RE.sub(" ", answer)
    words = _LAT_WORD.findall(text) if expected == "ar" else _AR_WORD.findall(text)
    return sorted({w for w in words if w.lower() not in src})
