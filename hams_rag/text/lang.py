"""Language detection for queries and documents.

Scope is Arabic (MSA, plus Saudi-dialect queries as a bonus) and English, so a script-based
detector is both sufficient and ~100x faster than a statistical language-ID model. It
counts Arabic-script words against Latin-script words:

* ``primary``: majority script ("ar" / "en"). This is the ``language_detected`` value in API
  responses, and the default answer language.
* ``code_switched``: True when the minority script has at least ``mixed_threshold`` of the
  words (default 10%), e.g. «أبغى أعرف الـ pricing حق الباقة المؤسسية» (1 of 7 words) is
  primary "ar", code-switched. Documents use a lower threshold (see ingestion), because an
  Arabic body with a few English terms is exactly the "mixed document" category.
* ``requested``: an explicit answer-language request ("answer in English",
  «جاوبني بالعربي»). When present it overrides ``primary`` for the answer language.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .normalize import normalize_for_search

Lang = Literal["ar", "en"]

_AR_WORD = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u06FA-\u06FC]+")
_LAT_WORD = re.compile(r"[A-Za-z\u00C0-\u024F]+")

# Patterns run on normalize_for_search() output (folded, lowercase).
_REQ_EN = re.compile(
    r"(\b(answer|reply|respond|write|explain|translate)\b.{0,25}\bin english\b)"
    r"|(\bin english\s*[?.!]*$)"
    r"|(بال(ا|)نجليز|بالانقليز|باللغه ال(ا|)نجليز)"
)
_REQ_AR = re.compile(
    r"(\b(answer|reply|respond|write|explain|translate)\b.{0,25}\bin arabic\b)"
    r"|(\bin arabic\s*[?.!]*$)"
    r"|(بالعربي|باللغه العربيه)"
)


@dataclass(frozen=True)
class LanguageInfo:
    primary: Lang
    code_switched: bool
    ar_ratio: float
    requested: Lang | None = None

    @property
    def response_language(self) -> Lang:
        return self.requested or self.primary

    @property
    def bucket(self) -> str:
        """Evaluation bucket: ar / en / mixed."""
        return "mixed" if self.code_switched else self.primary


def detect_language(
    text: str, default: Lang = "en", mixed_threshold: float = 0.1
) -> LanguageInfo:
    n_ar = len(_AR_WORD.findall(text))
    n_lat = len(_LAT_WORD.findall(text))
    total = n_ar + n_lat
    if total == 0:
        return LanguageInfo(primary=default, code_switched=False, ar_ratio=0.0)
    ar_ratio = n_ar / total
    primary: Lang = "ar" if n_ar >= n_lat else "en"
    minority = min(n_ar, n_lat) / total
    return LanguageInfo(
        primary=primary,
        code_switched=minority >= mixed_threshold and min(n_ar, n_lat) > 0,
        ar_ratio=round(ar_ratio, 3),
        requested=detect_requested_language(text),
    )


def detect_requested_language(text: str) -> Lang | None:
    folded = normalize_for_search(text)
    if _REQ_EN.search(folded):
        return "en"
    if _REQ_AR.search(folded):
        return "ar"
    return None
