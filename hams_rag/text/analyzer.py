"""Bilingual lexical analyzer used by Quick Search (index time and query time alike).

Pipeline
--------
1. Light pre-token normalization: NFKC, invisible chars, tashkeel, tatweel, digits,
   punctuation, thousands separators, lowercase.
2. Script-aware tokenization: Arabic runs, Latin runs and numbers are separate tokens, so
   code-switched text such as «الـpricing» or «14يوماً» splits correctly.
3. Product/ticket codes (``HMS-BR-220``, ``SKU4471``) also produce one joined token, so a
   query for "hmsbr220" or "HMS-BR-220" matches exactly. Codes are kept in a separate,
   non-positional list so they never break phrase matching.
4. Per-token folding (alef / ya / ta marbuta / hamza carriers), then stopword removal.
5. Two parallel token streams:
   * ``exact``: folded surface forms. Used for precision and phrase matching.
   * ``stems``: Light10 for Arabic, Snowball for English. Used for recall.

Negations (لا، لم، لن، ليس، غير / no, not, non, without) are deliberately NOT stopwords:
"refundable" vs "non-refundable" must stay distinguishable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .normalize import PRETOKEN_OPTIONS, SEARCH_OPTIONS, fold_arabic_letters, normalize
from .stemmers import light10, stem_english

_AR_LETTERS = "\u0621-\u063A\u0641-\u064A\u0671-\u06D3\u06FA-\u06FC"
_TOKEN_RE = re.compile(
    rf"(?P<num>\d+(?:\.\d+)?)|(?P<ar>[{_AR_LETTERS}]+)|(?P<lat>[a-z\u00C0-\u024F]+)"
)
# Alphanumeric codes: letters+digits joined by - _ / . (must contain both a letter and a digit)
_CODE_RE = re.compile(r"(?<![a-z0-9])[a-z0-9]+(?:[-_/.][a-z0-9]+)*(?![a-z0-9])")
_CODE_SEP_RE = re.compile(r"[-_/.]")
_HAS_LETTER = re.compile(r"[a-z]")
_HAS_DIGIT = re.compile(r"\d")

# Stored in folded form (ة→ه, ى→ي, أ→ا) because they are compared after folding.
_AR_STOPWORDS = {
    "ال", "في", "من", "الي", "علي", "عن", "مع", "ان", "او", "ثم", "حتي", "قد", "اذا", "اذ",
    "ما", "ماذا", "هي", "هو", "هم", "هل", "كم", "كيف", "متي", "اين", "لماذا", "ايه", "اي",
    "هذا", "هذه", "ذلك", "تلك", "هناك", "التي", "الذي", "الذين", "كان", "كانت", "يكون",
    "تكون", "به", "بها", "له", "لها", "لهم", "فيه", "فيها", "منه", "منها", "عليه", "عليها",
    "و", "ف", "ب", "ل", "ك", "يا", "انا", "نحن", "انت", "انتم", "لدي", "لديكم", "عند",
    # Polite / request fillers
    "ارجو", "اريد", "ممكن", "لو", "سمحت", "الرجاء", "رجاء",
    # Common Saudi-dialect fillers (bonus scope): «أبغى أعرف ...», «وش ...», «ودي ...»
    "ابغي", "ابغا", "ابي", "ودي", "وش", "ايش", "اعرف", "ابغاه", "عشان",
}
_EN_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am", "do", "does",
    "did", "of", "to", "in", "on", "at", "for", "by", "with", "from", "as", "about", "into",
    "and", "or", "but", "if", "then", "so", "than", "that", "this", "these", "those", "it",
    "its", "what", "which", "who", "whom", "how", "when", "where", "why", "i", "me", "my",
    "we", "our", "you", "your", "he", "she", "they", "them", "their", "can", "could",
    "would", "should", "will", "shall", "may", "might", "must", "please", "tell", "know",
    "want", "there", "here", "any", "some", "s", "t",
}


@dataclass
class AnalyzedText:
    exact: list[str] = field(default_factory=list)  # positional, folded surface forms
    stems: list[str] = field(default_factory=list)  # positional, stemmed
    codes: list[str] = field(default_factory=list)  # joined alphanumeric codes (non-positional)

    @property
    def is_empty(self) -> bool:
        return not (self.stems or self.codes)

    def exact_str(self) -> str:
        return " ".join(self.exact + self.codes)

    def stems_str(self) -> str:
        return " ".join(self.stems + self.codes)


def _codes(text: str) -> list[str]:
    out = []
    for match in _CODE_RE.finditer(text):
        raw = match.group(0)
        if _HAS_LETTER.search(raw) and _HAS_DIGIT.search(raw):
            joined = _CODE_SEP_RE.sub("", raw)
            if len(joined) >= 3:
                out.append(joined)
    return out


def analyze(text: str) -> AnalyzedText:
    pre = normalize(text, PRETOKEN_OPTIONS)
    result = AnalyzedText()
    for match in _TOKEN_RE.finditer(pre):
        kind = match.lastgroup
        tok = match.group(0)
        if kind == "num":
            result.exact.append(tok)
            result.stems.append(tok)
        elif kind == "ar":
            folded = fold_arabic_letters(tok, SEARCH_OPTIONS)
            if folded in _AR_STOPWORDS or len(folded) < 2:
                continue
            result.exact.append(folded)
            result.stems.append(light10(folded))
        else:  # latin
            if tok in _EN_STOPWORDS or len(tok) < 2:
                continue
            result.exact.append(tok)
            result.stems.append(stem_english(tok))
    result.codes = _codes(pre)
    return result


@dataclass
class QueryTerms:
    exact: list[str]  # ordered, may repeat (used for phrase matching)
    exact_unique: list[str]
    stems_unique: list[str]
    codes: list[str]

    @property
    def is_empty(self) -> bool:
        return not (self.stems_unique or self.codes)


def query_terms(text: str) -> QueryTerms:
    analyzed = analyze(text)
    return QueryTerms(
        exact=analyzed.exact,
        exact_unique=list(dict.fromkeys(analyzed.exact)),
        stems_unique=list(dict.fromkeys(analyzed.stems)),
        codes=list(dict.fromkeys(analyzed.codes)),
    )
