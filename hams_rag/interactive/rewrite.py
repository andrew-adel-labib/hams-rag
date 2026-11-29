"""Follow-up detection (the rewrite gate) and query rewriting.

The gate skips the rewriter for queries that are clearly standalone, saving the rewrite
latency on most first-turn-like questions. The rewriter itself is a small fine-tuned LLM
(Qwen3-1.7B + LoRA on its own vLLM instance); ``HeuristicRewriter`` is the CPU/test stand-in.
"""
from __future__ import annotations

import re

from .._compat import first_line
from ..generation.prompts import build_rewrite_messages
from ..models.llm import LLM
from ..text.analyzer import analyze
from ..text.normalize import normalize_for_search
from ..utils.cache import TTLCache

# Markers on search-normalized text (folded alef/ya/ta marbuta, lowercase).
_AR_MARKERS = re.compile(
    # demonstratives / "same" / "also" / dialect possessives anywhere; personal pronouns only after
    # a conjunction («وهي»), because «ما هي ...» is the standard STANDALONE question form.
    r"(^|\s)(و?(هذا|هذه|ذلك|تلك|نفس|كذلك|ايضا|طيب|طب)|و(هو|هي|هم)|وماذا|وما|وكم|وهل|ومتي|واين|وكيف"
    r"|حقها|حقه|حقهم|منها|عنها)(\s|$|\?)")
_AR_SUFFIX_PRONOUN = re.compile(r"[\u0621-\u064A]{2,}(ها|ه|هم)$")
_EN_MARKERS = re.compile(
    r"(^|\s)(it|its|that|this|those|these|they|them|their|what about|how about|also|same|there|and)(\s|$|\?)")


def needs_rewrite(query: str, turn_index: int) -> bool:
    if turn_index <= 1:
        return False
    norm = normalize_for_search(query)
    content = analyze(query).exact
    if _AR_MARKERS.search(norm) or _EN_MARKERS.search(norm):
        return True
    if len(content) <= 2:
        return True
    if len(content) <= 3 and any(_AR_SUFFIX_PRONOUN.search(t) for t in norm.split()):
        return True
    return False


class HeuristicRewriter:
    """Appends the previous standalone query's content words missing from the follow-up."""

    model_id = "heuristic"

    async def rewrite(self, history: list[tuple[str, str]], query: str, prev_rewritten: str | None,
                      use_cache: bool = True) -> str:
        from ..text.lang import detect_language

        prev = prev_rewritten or (history[-1][0] if history else "")
        if prev and detect_language(prev).primary != detect_language(query).primary:
            prev = re.sub(r"\s*\(.*?\)\s*$", "", prev)  # keep only same-script words below
        have = set(analyze(query).stems)
        carry = [w for w, s in zip(analyze(prev).exact, analyze(prev).stems) if s not in have]
        same_script = (lambda w: bool(re.search(r"[\u0600-\u06FF]", w))) if detect_language(query).primary == "ar" \
            else (lambda w: bool(re.search(r"[A-Za-z]", w)))
        surface = [w for w in re.findall(r"\S+", prev)
                   if normalize_for_search(w).strip("?.,()") in carry and same_script(w)]
        return f"{query.rstrip('?؟ ')} ({' '.join(surface[-4:])})" if surface else query


class LLMRewriter:
    def __init__(self, llm: LLM, max_tokens: int = 48):
        self.llm, self.max_tokens = llm, max_tokens
        self.model_id = llm.model_id
        self.cache = TTLCache(max_items=4096, ttl_s=1800)

    async def rewrite(self, history: list[tuple[str, str]], query: str, prev_rewritten: str | None,
                      use_cache: bool = True) -> str:
        key = (tuple(h[0] for h in history), query)
        hit = self.cache.get(key) if use_cache else None
        if hit:
            return hit
        out = await self.llm.complete(build_rewrite_messages(history, query), self.max_tokens, 0.0)
        out = first_line(out).strip().strip('"«»“”').strip()
        if not out or len(out) > 4 * max(len(query), 40):  # malformed -> fall back to the raw query
            out = query
        self.cache.set(key, out)
        return out
