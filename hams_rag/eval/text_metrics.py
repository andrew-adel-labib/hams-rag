"""Reference-based text metrics that behave correctly on Arabic.

* ROUGE-L is computed here on the project's analyzer tokens. The popular `rouge-score`
  package drops non-Latin characters with its default tokenizer, silently giving Arabic a
  score of 0.
* BLEU and chrF use sacrebleu (tokenize='intl' handles Unicode punctuation). chrF is the most
  informative for Arabic: it is character-based and tolerant of rich morphology.
"""
from __future__ import annotations

from ..generation.citations import strip_markers
from ..text.analyzer import analyze


def _tokens(text: str) -> list[str]:
    a = analyze(strip_markers(text))
    return a.exact + a.codes


def rouge_l_f(candidate: str, reference: str) -> float:
    c, r = _tokens(candidate), _tokens(reference)
    if not c or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for x in c:
        cur = [0]
        for j, y in enumerate(r, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(c), lcs / len(r)
    return 2 * p * rec / (p + rec)


def corpus_bleu_chrf(candidates: list[str], references: list[str]) -> dict:
    try:
        import sacrebleu
    except ImportError:
        return {"bleu": None, "chrf": None}
    cands = [strip_markers(c) for c in candidates]
    refs = [[strip_markers(r) for r in references]]
    if not cands:
        return {"bleu": None, "chrf": None}
    return {"bleu": round(sacrebleu.corpus_bleu(cands, refs, tokenize="intl").score, 2),
            "chrf": round(sacrebleu.corpus_chrf(cands, refs).score, 2)}


def sentence_chrf(candidate: str, reference: str) -> float:
    try:
        import sacrebleu
    except ImportError:
        return float("nan")
    return round(sacrebleu.sentence_chrf(strip_markers(candidate), [strip_markers(reference)]).score, 2)
