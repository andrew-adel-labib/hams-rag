"""Arabic / English text normalization.

Two strengths are provided, and the split is deliberate:

* ``normalize_for_search`` (aggressive) feeds the lexical BM25 analyzer. It folds
  orthographic variants that users type inconsistently (alef forms, ya/alef maqsura,
  ta marbuta, hamza carriers) so that keyword matching is robust.
* ``normalize_for_dense`` (light) feeds the embedding model and the reranker. Those
  models were pre-trained on real orthography, so we only remove noise (diacritics,
  tatweel, invisible bidi marks, presentation forms) and unify digits, and we keep
  letter identity intact.

The original text is never modified in storage; it is what we display and cite.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Harakat (fatha, damma, kasra, tanween, shadda, sukun ...), Quranic annotation signs and
# the superscript alef. Ranges follow the Unicode Arabic block.
_TASHKEEL_RE = re.compile(
    "[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]"
)
_TATWEEL = "\u0640"
# Zero-width characters and bidi controls that PDFs / web pages inject between letters.
_INVISIBLE_RE = re.compile("[\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF\u00AD\u061C]")
_WS_RE = re.compile(r"\s+")
# "1,250,000" / "1٬250" -> "1250000". Only strips a separator followed by exactly 3 digits.
_THOUSANDS_RE = re.compile(r"(?<=\d)[,\u066C](?=\d{3}(?!\d))")

_DIGITS = str.maketrans(
    "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"  # Eastern Arabic ٠-٩
    "\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9",  # Persian/Urdu ۰-۹
    "0123456789" * 2,
)
_PUNCT = str.maketrans(
    {
        "\u060C": ",",  # ، Arabic comma
        "\u061B": ";",  # ؛ Arabic semicolon
        "\u061F": "?",  # ؟ Arabic question mark
        "\u066A": "%",  # ٪ Arabic percent
        "\u066B": ".",  # ٫ Arabic decimal separator
        "\u00AB": '"',  # «
        "\u00BB": '"',  # »
    }
)
_ALEF_RE = re.compile("[\u0622\u0623\u0625\u0671\u0672\u0673]")  # آ أ إ ٱ and rare variants
_YA_MAP = str.maketrans({"\u0649": "\u064A", "\u06CC": "\u064A"})  # ى ی -> ي
_TA_MARBUTA_MAP = str.maketrans({"\u0629": "\u0647"})  # ة -> ه
_HAMZA_CARRIER_MAP = str.maketrans({"\u0624": "\u0648", "\u0626": "\u064A"})  # ؤ -> و, ئ -> ي
_PERSIAN_LETTER_MAP = str.maketrans({"\u06A9": "\u0643"})  # ک -> ك


@dataclass(frozen=True)
class NormalizationOptions:
    unicode_nfkc: bool = True  # decomposes Arabic presentation forms (common in PDFs)
    remove_invisible: bool = True
    remove_tashkeel: bool = True
    remove_tatweel: bool = True
    unify_digits: bool = True
    unify_punctuation: bool = True
    strip_thousands_separators: bool = True
    fold_alef: bool = True
    fold_ya: bool = True
    fold_ta_marbuta: bool = True
    fold_hamza_carriers: bool = True
    lowercase: bool = True
    collapse_whitespace: bool = True


SEARCH_OPTIONS = NormalizationOptions()
DENSE_OPTIONS = NormalizationOptions(
    strip_thousands_separators=False,
    fold_alef=False,
    fold_ya=False,
    fold_ta_marbuta=False,
    fold_hamza_carriers=False,
    lowercase=False,
)
# Used by the analyzer before tokenization: removes noise but leaves letter folding to
# the per-token step, so stopword lists and the stemmer see one canonical form.
PRETOKEN_OPTIONS = NormalizationOptions(
    fold_alef=False, fold_ya=False, fold_ta_marbuta=False, fold_hamza_carriers=False
)


def normalize(text: str, opts: NormalizationOptions = SEARCH_OPTIONS) -> str:
    if not text:
        return ""
    if opts.unicode_nfkc:
        text = unicodedata.normalize("NFKC", text)
    if opts.remove_invisible:
        text = _INVISIBLE_RE.sub("", text)
    if opts.remove_tashkeel:
        text = _TASHKEEL_RE.sub("", text)
    if opts.remove_tatweel:
        text = text.replace(_TATWEEL, "")
    if opts.unify_digits:
        text = text.translate(_DIGITS)
    if opts.unify_punctuation:
        text = text.translate(_PUNCT)
    if opts.strip_thousands_separators:
        text = _THOUSANDS_RE.sub("", text)
    text = fold_arabic_letters(text, opts)
    if opts.lowercase:
        text = text.lower()
    if opts.collapse_whitespace:
        text = _WS_RE.sub(" ", text).strip()
    return text


def fold_arabic_letters(text: str, opts: NormalizationOptions = SEARCH_OPTIONS) -> str:
    """Letter-level folding only (no NFKC, no whitespace changes)."""
    if opts.fold_alef:
        text = _ALEF_RE.sub("\u0627", text)
    if opts.fold_ya:
        text = text.translate(_YA_MAP)
    if opts.fold_ta_marbuta:
        text = text.translate(_TA_MARBUTA_MAP)
    if opts.fold_hamza_carriers:
        text = text.translate(_HAMZA_CARRIER_MAP)
    return text.translate(_PERSIAN_LETTER_MAP)


def normalize_for_search(text: str) -> str:
    return normalize(text, SEARCH_OPTIONS)


def normalize_for_dense(text: str) -> str:
    return normalize(text, DENSE_OPTIONS)
