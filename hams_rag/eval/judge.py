"""LLM-as-judge metrics with an OPEN model (RAGAS/ALCE-equivalent definitions, transparent prompts).

Recommended judge: a model from a DIFFERENT family than the generator to reduce self-preference
bias (e.g. Mistral-Small-3.x-24B-Instruct AWQ, Apache-2.0, served by vLLM). Validate the judge
against the human ratings (Spearman per language) before trusting it.

Metrics
  faithfulness       share of answer claims supported by the retrieved context (RAGAS definition)
  answer_relevance   does the answer address the question: 1 / 0.5 / 0
  context_precision  rank-weighted precision of useful contexts (RAGAS average-precision form)
  context_recall     share of reference-answer claims attributable to the retrieved context
  citation recall / precision   ALCE: entailment of each sentence by its cited chunks; a citation
                     is precise if it supports the sentence alone, or is needed for support
``HeuristicJudge`` gives deterministic lexical approximations for CPU smoke runs only; reports
always record which judge produced the numbers.
"""
from __future__ import annotations

import json
import re

import httpx

from ..generation.grounding import extract_numbers
from ..text.analyzer import analyze

_JSON = re.compile(r"(\{.*\}|\[.*\])", re.DOTALL)


class OpenAIJudge:
    name = "llm"

    def __init__(self, url: str, model: str, api_key: str = "EMPTY", timeout: float = 120):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model = model
        self._c = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})

    def _ask(self, prompt: str):
        body = {"model": self.model, "temperature": 0.0, "max_tokens": 1024,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": "You are a strict evaluator. Output only JSON."},
                             {"role": "user", "content": prompt}]}
        for _ in range(3):
            try:
                r = self._c.post(self.url, json=body)
                r.raise_for_status()
                text = re.sub(r"<think>.*?</think>", "", r.json()["choices"][0]["message"]["content"] or "", flags=re.DOTALL)
                m = _JSON.search(text)
                if m:
                    return json.loads(m.group(1))
            except Exception:
                continue
        return None

    def entails(self, premise: str, hypothesis: str) -> bool:
        d = self._ask(f"Premise:\n{premise}\n\nStatement:\n{hypothesis}\n\nIs the statement fully supported by the "
                      'premise (numbers, names and negations must match)? Return {"supported": true|false}.')
        return bool(d and d.get("supported"))

    def faithfulness(self, answer: str, context: str) -> float:
        d = self._ask(f"Context:\n{context}\n\nAnswer:\n{answer}\n\nSplit the answer into atomic factual claims and "
                      'judge each against the context. Return {"claims": [{"claim": str, "supported": bool}]}.')
        claims = (d or {}).get("claims") or []
        return sum(1 for c in claims if c.get("supported")) / len(claims) if claims else 0.0

    def answer_relevance(self, question: str, answer: str) -> float:
        d = self._ask(f"Question: {question}\nAnswer: {answer}\nDoes the answer address the question? "
                      'Return {"score": 1 | 0.5 | 0} (1 = fully, 0.5 = partly, 0 = not).')
        try:
            return float((d or {}).get("score", 0))
        except (TypeError, ValueError):
            return 0.0

    def context_useful(self, question: str, reference: str, context: str) -> bool:
        d = self._ask(f"Question: {question}\nReference answer: {reference}\nContext:\n{context}\n"
                      'Is this context useful for producing the reference answer? Return {"useful": true|false}.')
        return bool(d and d.get("useful"))

    def context_recall(self, reference: str, context: str) -> float:
        d = self._ask(f"Context:\n{context}\n\nReference answer:\n{reference}\n\nSplit the reference answer into "
                      'atomic claims; mark each attributable to the context or not. '
                      'Return {"claims": [{"claim": str, "attributable": bool}]}.')
        claims = (d or {}).get("claims") or []
        return sum(1 for c in claims if c.get("attributable")) / len(claims) if claims else 0.0

    def same_query(self, a: str, b: str) -> bool:
        d = self._ask(f"Query A: {a}\nQuery B: {b}\nDo both queries ask for the same information (language may differ)? "
                      'Return {"same": true|false}.')
        return bool(d and d.get("same"))


class HeuristicJudge:
    """Lexical approximations (CPU smoke tests only)."""

    name = "heuristic"

    @staticmethod
    def _cov(h: str, p: str) -> float:
        hs, ps = set(analyze(h).stems), set(analyze(p).stems)
        return len(hs & ps) / len(hs) if hs else 0.0

    def entails(self, premise: str, hypothesis: str) -> bool:
        return extract_numbers(hypothesis) <= extract_numbers(premise) and self._cov(hypothesis, premise) >= 0.6

    def faithfulness(self, answer: str, context: str) -> float:
        sents = [s for s in re.split(r"(?<=[.!?\u061F])\s+", answer) if s.strip()]
        return sum(self.entails(context, s) for s in sents) / len(sents) if sents else 0.0

    def answer_relevance(self, question: str, answer: str) -> float:
        c = self._cov(question, answer)
        return 1.0 if c >= 0.5 else 0.5 if c >= 0.2 else 0.0

    def context_useful(self, question: str, reference: str, context: str) -> bool:
        return self._cov(reference, context) >= 0.5

    def context_recall(self, reference: str, context: str) -> float:
        return 1.0 if self.entails(context, reference) else self._cov(reference, context)

    def same_query(self, a: str, b: str) -> bool:
        return self._cov(a, b) >= 0.6 and self._cov(b, a) >= 0.6


def context_precision(flags: list[bool]) -> float:
    """RAGAS-style: mean of precision@k over the ranks k where the context is useful."""
    hits, total = 0, 0.0
    for k, useful in enumerate(flags, start=1):
        if useful:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def citation_scores(judge, sentence_cites: list[tuple[str, list[int]]], cited_texts: dict[int, str]) -> dict:
    """ALCE citation recall / precision for one answer."""
    rec_hits, n_sent, prec_hits, n_cites = 0, 0, 0, 0
    for sent, ids in sentence_cites:
        n_sent += 1
        ids = [i for i in ids if i in cited_texts]
        if not ids:
            continue
        full = judge.entails("\n".join(cited_texts[i] for i in ids), sent)
        rec_hits += full
        for i in ids:
            n_cites += 1
            alone = judge.entails(cited_texts[i], sent)
            needed = full and len(ids) > 1 and not judge.entails(
                "\n".join(cited_texts[j] for j in ids if j != i), sent)
            prec_hits += 1 if (alone or needed) else 0
    return {"citation_recall": rec_hits / n_sent if n_sent else 0.0,
            "citation_precision": prec_hits / n_cites if n_cites else 0.0}


def build_judge(kind: str, url: str | None = None, model: str | None = None):
    if kind == "openai":
        return OpenAIJudge(url, model)
    if kind == "heuristic":
        return HeuristicJudge()
    return None
