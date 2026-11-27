"""Dataset builders shared by template (no-LLM) and teacher-LLM generation.

Key design decisions (documented in DATASHEET.md):
* Positives are derived from FACT IDS, not only from the chunk a query was written for:
  every chunk that contains the asked fact is a positive -> far fewer false negatives.
* Buckets are defined by query language vs document language: ar, en, mixed (code-switched
  query), dialect, xl_ar2en (Arabic query -> English doc), xl_en2ar.
* Designed hard negatives = chunks of confuser sections (same `group`, other entity).
* Splits are by DOCUMENT (stratified by doc language) so test documents are never trained on.
"""
from __future__ import annotations

import hashlib
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable

from ..index.keyword import KeywordIndex
from ..schema import Chunk
from ..text.analyzer import analyze, query_terms
from ..text.lang import detect_language
from ..text.normalize import normalize_for_search
from .bible import Bible, Fact, to_eastern_digits

QUERY_LANGS = ("ar", "en", "mixed", "dialect")


def stable_id(prefix: str, *parts: str) -> str:
    return prefix + "_" + hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:10]


# ---------------------------------------------------------------------------- facts -> chunks
def contains_needle(haystack_norm: str, needle_norm: str) -> bool:
    """Numbers must match as whole numbers ("5" must not match "250"); text as substrings."""
    if re.fullmatch(r"[\d.]+", needle_norm):
        return re.search(rf"(?<![\d.]){re.escape(needle_norm)}(?![\d.])", haystack_norm) is not None
    return needle_norm in haystack_norm


def map_facts_to_chunks(bible: Bible, chunks_by_doc: dict[str, list[Chunk]]) -> tuple[dict, list]:
    fact_chunks: dict[str, list[str]] = {}
    unmatched = []
    for topic, section, fact in bible.facts():
        doc_chunks = chunks_by_doc.get(topic.doc_id, [])
        needles = [normalize_for_search(m) for m in fact.match] or [normalize_for_search(
            next(iter(fact.statement.values())))[:40]]
        hits = [c.chunk_id for c in doc_chunks
                if all(contains_needle(normalize_for_search(f"{c.section} {c.text}"), n) for n in needles)]
        if not hits:  # fall back to the section heading (LLM prose may reword the match strings)
            heading = normalize_for_search(section.heading.get("ar" if topic.language != "en" else "en", ""))
            hits = [c.chunk_id for c in doc_chunks if heading and heading in normalize_for_search(c.section)]
        if not hits:
            unmatched.append(fact.id)
        fact_chunks[fact.id] = hits
    return fact_chunks, unmatched


def bucket_for(query: str, query_lang: str, doc_base_lang: str) -> str:
    if query_lang == "dialect":
        return "dialect"
    if query_lang == "mixed" or detect_language(query).code_switched:
        return "mixed"
    if query_lang == doc_base_lang:
        return query_lang
    return "xl_ar2en" if query_lang == "ar" else "xl_en2ar"


def tags_for(query: str, answer: str = "") -> list[str]:
    tags = []
    if re.search(r"[0-9\u0660-\u0669]", query + " " + answer):
        tags.append("numeric")
    if len(query.split()) >= 25:
        tags.append("long")
    if re.search(r"(^|\s)(لا|لم|لن|ليس|غير|not|no|non|without)(\s|$)", query.lower()):
        tags.append("negation")
    return tags


# ---------------------------------------------------------------------------- retrieval examples
def template_examples(bible: Bible, fact_chunks: dict[str, list[str]]) -> list[dict]:
    out = []
    for topic, section, fact in bible.facts():
        if not fact_chunks.get(fact.id):
            continue
        for lang in QUERY_LANGS:
            for i, q in enumerate(fact.questions.get(lang, [])):
                ans_lang = "en" if lang == "en" else "ar"
                out.append({
                    "query_id": stable_id("q", fact.id, lang, str(i), q), "query": q, "query_language": lang,
                    "bucket": bucket_for(q, lang, topic.base_language),
                    "tags": tags_for(q, fact.answer[ans_lang]), "positive_chunk_ids": fact_chunks[fact.id],
                    "fact_ids": [fact.id], "doc_id": topic.doc_id, "topic_id": topic.id,
                    "section_id": section.id, "query_type": "natural", "source": "template", "aug_type": None,
                })
    return out


def llm_examples(teacher, chunks: list[Chunk], chunk_facts: dict[str, list[str]],
                 fact_chunks: dict[str, list[str]], doc_lang: dict[str, str], topic_of: dict[str, str]) -> list[dict]:
    from .teacher import PROMPT_QUERIES, SYS_DATA

    def one(chunk: Chunk):
        base = "en" if doc_lang.get(chunk.doc_id) == "en" else "ar"
        long_lang = "Arabic" if base == "en" else "English"  # long questions double as cross-lingual
        data = teacher.json(SYS_DATA, PROMPT_QUERIES.format(passage=chunk.embedding_text(), long_lang=long_lang),
                            validate=lambda d: isinstance(d, list) and all("query" in x for x in d))
        rows = []
        facts = chunk_facts.get(chunk.chunk_id, [])
        positives = sorted({chunk.chunk_id} | {c for f in facts for c in fact_chunks.get(f, [])
                                               if set(facts) <= {ff for ff, cs in fact_chunks.items() if c in cs}})
        for i, item in enumerate(data or []):
            q = str(item.get("query", "")).strip()
            lang = item.get("language") if item.get("language") in QUERY_LANGS else detect_language(q).primary
            if not q:
                continue
            rows.append({
                "query_id": stable_id("q", chunk.chunk_id, str(i), q), "query": q, "query_language": lang,
                "bucket": bucket_for(q, lang, base), "tags": tags_for(q), "positive_chunk_ids": positives,
                "fact_ids": facts, "doc_id": chunk.doc_id, "topic_id": topic_of.get(chunk.doc_id, chunk.doc_id),
                "section_id": chunk.section, "query_type": item.get("type", "natural"), "source": "teacher",
                "aug_type": None, "source_chunk_id": chunk.chunk_id,
            })
        return rows

    return [r for rows in teacher.map(one, chunks) for r in rows]


# ---------------------------------------------------------------------------- hard negatives
def add_hard_negatives(examples: list[dict], bible: Bible, fact_chunks: dict[str, list[str]],
                       keyword: KeywordIndex, boosts: dict, n_bm25: int = 3, n_confusers: int = 2) -> None:
    section_of_fact = {f.id: (t, s) for t, s, f in bible.facts()}
    for ex in examples:
        positives = set(ex["positive_chunk_ids"])
        pos_facts = set(ex["fact_ids"])
        # chunks that share any fact with the positives are NOT negatives
        unsafe = positives | {c for f in pos_facts for c in fact_chunks.get(f, [])}
        confusers: list[str] = []
        for f in ex["fact_ids"]:
            if f not in section_of_fact:
                continue
            topic, section = section_of_fact[f]
            for sib in bible.siblings(topic, section):
                for sf in sib.facts:
                    confusers += [c for c in fact_chunks.get(sf.id, []) if c not in unsafe]
        confusers = list(dict.fromkeys(confusers))[:n_confusers]
        bm25 = [h.chunk_id for h in keyword.search(query_terms(ex["query"]), 20, boosts)
                if h.chunk_id not in unsafe and h.chunk_id not in confusers][:n_bm25]
        ex["designed_negative_chunk_ids"] = confusers
        ex["bm25_negative_chunk_ids"] = bm25
        ex["hard_negative_chunk_ids"] = confusers + bm25
        if confusers and "confuser" not in ex["tags"]:
            ex["tags"].append("confuser")


# ---------------------------------------------------------------------------- filtering
def filter_examples(examples: list[dict], chunk_text: dict[str, str], overlap_cap: float | None = 0.7,
                    min_words: int = 2, max_words: int = 80) -> tuple[list[dict], dict]:
    stats = Counter()
    kept, seen = [], set()
    for ex in examples:
        q = ex["query"]
        n = len(q.split())
        stats["in"] += 1
        if not (min_words <= n <= max_words):
            stats["drop_length"] += 1
            continue
        info = detect_language(q)
        expected = {"ar": "ar", "dialect": "ar", "en": "en"}.get(ex["query_language"])
        if expected and info.primary != expected:
            stats["drop_language"] += 1
            continue
        key = normalize_for_search(q)
        if key in seen:
            stats["drop_duplicate"] += 1
            continue
        seen.add(key)
        if overlap_cap is not None and ex.get("query_type") != "keyword" and ex.get("source") == "teacher":
            qs = set(analyze(q).stems)
            cs = set()
            for c in ex["positive_chunk_ids"]:
                cs |= set(analyze(chunk_text.get(c, "")).stems)
            if qs and len(qs & cs) / len(qs) > overlap_cap and len(qs) >= 6:
                stats["drop_overlap"] += 1
                continue
        kept.append(ex)
        stats["kept"] += 1
    return kept, dict(stats)


# ---------------------------------------------------------------------------- augmentation
_AR_LETTER = re.compile(r"[\u0628-\u064A]")
_DIACRITICS = ["\u064E", "\u064F", "\u0650", "\u0652"]


def aug_numerals(q: str) -> str | None:
    if re.search(r"\d", q):
        return to_eastern_digits(q)
    if re.search(r"[\u0660-\u0669]", q):
        return q.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return None


def aug_orthographic(q: str, rng: random.Random) -> str | None:
    if not _AR_LETTER.search(q):
        return None
    words = q.split()
    out = []
    for w in words:
        if w.startswith("ا") and len(w) > 3 and rng.random() < 0.5:
            w = rng.choice(["أ", "إ"]) + w[1:]
        if w.endswith("ي") and rng.random() < 0.3:
            w = w[:-1] + "ى"
        if rng.random() < 0.3:  # sprinkle diacritics
            w = "".join(ch + (rng.choice(_DIACRITICS) if _AR_LETTER.match(ch) and rng.random() < 0.3 else "")
                        for ch in w)
        out.append(w)
    new = " ".join(out)
    return new if new != q else None


def aug_typo(q: str, rng: random.Random) -> str | None:
    words = [i for i, w in enumerate(q.split()) if len(w) >= 5]
    if not words:
        return None
    parts = q.split()
    i = rng.choice(words)
    w = parts[i]
    j = rng.randrange(1, len(w) - 2)
    parts[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(parts)


def augment(examples: list[dict], seed: int = 13, max_share: float = 0.3, teacher=None) -> list[dict]:
    rng = random.Random(seed)
    budget = int(len(examples) * max_share)
    out: list[dict] = []
    cands = examples[:]
    rng.shuffle(cands)
    for ex in cands:
        if len(out) >= budget:
            break
        for name, fn in (("numerals", aug_numerals), ("orthographic", lambda q: aug_orthographic(q, rng)),
                         ("typo", lambda q: aug_typo(q, rng))):
            new = fn(ex["query"])
            if new and len(out) < budget:
                out.append({**ex, "query": new, "query_id": stable_id("a", ex["query_id"], name), "aug_type": name,
                            "tags": list(ex["tags"])})
    if teacher is not None:  # back-translation / paraphrase with the teacher LLM
        from .teacher import PROMPT_TRANSLATE, SYS_DATA

        picked = cands[: max(0, budget - len(out))]

        def bt(ex):
            target = "English" if ex["query_language"] in ("ar", "dialect", "mixed") else "Modern Standard Arabic"
            d = teacher.json(SYS_DATA, PROMPT_TRANSLATE.format(target=target, query=ex["query"]),
                             validate=lambda x: isinstance(x, dict) and x.get("query"))
            if not d:
                return None
            lang = "en" if target == "English" else "ar"
            doc_base = "en" if ex["bucket"] in ("en", "xl_ar2en") else "ar"
            return {**ex, "query": d["query"], "query_language": lang, "bucket": bucket_for(d["query"], lang, doc_base),
                    "query_id": stable_id("a", ex["query_id"], "bt"), "aug_type": "back_translation"}

        out += [r for r in teacher.map(bt, picked) if r]
    return out


# ---------------------------------------------------------------------------- QA + unanswerable
def build_qa(examples: list[dict], bible: Bible, unanswerable_share: float = 0.15, seed: int = 7) -> list[dict]:
    facts = {f.id: f for _, _, f in bible.facts()}
    rng = random.Random(seed)
    rows = []
    for ex in examples:
        if ex.get("aug_type") or not ex["fact_ids"] or ex["fact_ids"][0] not in facts:
            continue
        lang = "en" if ex["query_language"] == "en" else "ar"
        rows.append({"qa_id": "qa_" + ex["query_id"], "question": ex["query"], "language": lang,
                     "bucket": ex["bucket"], "tags": ex["tags"], "answerable": True,
                     "reference_answer": facts[ex["fact_ids"][0]].answer[lang] + " [1]",
                     "gold_chunk_ids": ex["positive_chunk_ids"], "fact_ids": ex["fact_ids"]})
    n_un = max(1, int(len(rows) * unanswerable_share / (1 - unanswerable_share))) if rows else 0
    pool = [(q, lang) for lang in ("ar", "en") for q in bible.unanswerable.get(lang, [])]
    rng.shuffle(pool)
    for q, lang in pool[:n_un]:
        rows.append({"qa_id": stable_id("qa_un", q), "question": q, "language": lang, "bucket": lang,
                     "tags": ["unanswerable"], "answerable": False, "reference_answer": "NOT_FOUND",
                     "gold_chunk_ids": [], "fact_ids": []})
    return rows


# ---------------------------------------------------------------------------- conversations
_GENERIC_FOLLOWUP = {"ar": "وماذا عن {x}؟", "en": "What about {x}?"}


def template_conversations(bible: Bible, fact_chunks: dict[str, list[str]], seed: int = 11,
                           switch_share: float = 0.3) -> list[dict]:
    """Per topic: turn 1 a full question, then follow-ups that rely on the history
    (authored elliptical follow-ups, or 'what about <next section>'), with language switches."""
    rng = random.Random(seed)
    convs = []
    for topic in bible.topics:
        facts = [(s, f) for s in topic.sections for f in s.facts if fact_chunks.get(f.id)]
        if len(facts) < 2:
            continue
        for variant in range(2):
            lang = ["ar", "en"][(variant + len(topic.id)) % 2]
            switch_at = rng.choice([2, 3]) if rng.random() < switch_share else None
            turns = []
            s0, f0 = facts[0]
            q0 = (f0.questions.get(lang) or f0.questions.get("ar") or f0.questions.get("en"))[0]
            turns.append(_turn(q0, q0, f0, lang, fact_chunks))
            for k, (s, f) in enumerate(facts[1:4], start=2):
                if switch_at and k >= switch_at:
                    lang = "en" if lang == "ar" else "ar"
                standalone = (f.questions.get(lang) or [None])[0]
                if not standalone:
                    continue
                follow = f.followup.get(lang) or _GENERIC_FOLLOWUP[lang].format(x=s.heading[lang if lang in s.heading else "en"])
                turns.append(_turn(follow, standalone, f, lang, fact_chunks))
            if len(turns) >= 2:
                convs.append({"conversation_id": stable_id("c", topic.id, str(variant)), "topic_id": topic.id,
                              "doc_id": topic.doc_id, "language_switch": switch_at is not None, "turns": turns})
    return convs


def _turn(query: str, standalone: str, fact: Fact, lang: str, fact_chunks) -> dict:
    return {"query": query, "gold_rewrite": standalone, "language": lang, "fact_ids": [fact.id],
            "gold_chunk_ids": fact_chunks[fact.id], "reference_answer": fact.answer[lang] + " [1]"}


# ---------------------------------------------------------------------------- splits
def split_documents(doc_langs: dict[str, str], ratios=(0.7, 0.1, 0.2), seed: int = 42) -> dict[str, str]:
    """Stratified by document language. Every split gets >=1 doc per language when possible."""
    rng = random.Random(seed)
    by_lang: dict[str, list[str]] = defaultdict(list)
    for d, lang in sorted(doc_langs.items()):
        by_lang[lang].append(d)
    assign = {}
    for docs in by_lang.values():
        rng.shuffle(docs)
        n = len(docs)
        n_test = max(1, round(n * ratios[2])) if n >= 3 else (1 if n == 2 else 0)
        n_val = max(1, round(n * ratios[1])) if n >= 4 else 0
        for i, d in enumerate(docs):
            assign[d] = "test" if i < n_test else "validation" if i < n_test + n_val else "train"
    return assign


def split_counts(rows: Iterable[dict], key: str = "bucket") -> dict:
    return dict(Counter(r[key] for r in rows))
