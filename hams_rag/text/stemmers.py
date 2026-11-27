"""Stemmers.

Arabic: Light10 light stemmer (Larkey, Ballesteros & Connell, 2007), applied to text that
has already been letter-folded (alef / ya / ta-marbuta). Light stemming strips frequent
prefixes and suffixes without trying to recover roots. Root extraction (e.g. ISRI)
conflates unrelated words and hurts precision. The Snowball Arabic stemmer was evaluated
and rejected because it is inconsistent on this corpus' vocabulary: «الضمان»→«الضم» vs
«ضمان»→«ضمان», and «طلبات»→«طلبا» vs «الطلبات»→«طلب».

Two documented deviations from the original Light10:
* A suffix is only removed if at least ``min_stem_len`` (default 3) letters remain. This
  limits over-stemming of short words (e.g. «ضمان» stays «ضمان», not «ضم»).
* A final alef is stripped from words of length >= 4. Removing tanween fatha turns
  «يوماً» into «يوما»; without this step it would never match «يوم».

English: Snowball (Porter2) via PyStemmer. PyStemmer objects are not documented as
thread-safe, so one instance is kept per thread (the API serves requests on a thread pool).
"""
from __future__ import annotations

import threading
from functools import lru_cache

import Stemmer

# Inputs are expected to be letter-folded already (ة→ه, ى→ي, أإآ→ا).
_AR_DEFINITE_ARTICLES = ("وال", "بال", "كال", "فال", "لل", "ال")  # longest first
_AR_SUFFIXES = ("ها", "ان", "ات", "ون", "ين", "يه", "ه", "ي")


@lru_cache(maxsize=200_000)
def light10(word: str, min_stem_len: int = 3) -> str:
    w = word
    # 1) conjunction waw
    if len(w) > 3 and w.startswith("و"):
        w = w[1:]
    # 2) one definite-article prefix
    for prefix in _AR_DEFINITE_ARTICLES:
        if w.startswith(prefix) and len(w) - len(prefix) >= 2:
            w = w[len(prefix):]
            break
    # 3) tanween-fatha alef (deviation, see module docstring)
    if len(w) >= 4 and w.endswith("ا") and not w.endswith(("ها", "نا")):
        w = w[:-1]
    # 4) suffixes, each considered once, in Light10 order
    for suffix in _AR_SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= min_stem_len:
            w = w[: -len(suffix)]
    return w


_local = threading.local()


def _english() -> Stemmer.Stemmer:
    stemmer = getattr(_local, "en", None)
    if stemmer is None:
        stemmer = Stemmer.Stemmer("english")
        stemmer.maxCacheSize = 50_000
        _local.en = stemmer
    return stemmer


def stem_english(word: str) -> str:
    return _english().stemWord(word)
