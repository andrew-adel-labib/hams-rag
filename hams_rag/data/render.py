"""Template rendering of bible topics into knowledge-bank documents (no LLM needed).

Used by ``prepare_data.py --llm none`` (CI, smoke runs) and as the factual skeleton the
teacher LLM expands in ``--llm openai`` mode. Two pages per section pair, page markers,
YAML front matter, Eastern digits where the topic asks for them.
"""
from __future__ import annotations

from .bible import Bible, Topic, statement_for, to_eastern_digits

_CONTACT = {
    "ar": "للاستفسار يمكن التواصل مع خدمة العملاء على الرقم الموحد 920001234.",
    "en": "For questions, contact customer service on 920001234.",
}


def render_topic(bible: Bible, topic: Topic, prose: dict[str, str] | None = None) -> str:
    """prose: optional LLM-written paragraph per section id (keeps every fact statement)."""
    lang = topic.language
    title_lang = "ar" if lang in ("ar", "mixed") else "en"
    lines = ["---", f"doc_id: {topic.doc_id}", f"title: \"{topic.title[title_lang]}\"",
             f"language: {lang}", f"category: {topic.doc_type}", f"source: {topic.source}",
             f"topic_id: {topic.id}", "---", f"# {topic.title[title_lang]}", ""]
    for i, section in enumerate(topic.sections):
        if i % 2 == 0:
            lines += [f"<!-- page: {i // 2 + 1} -->", ""]
        lines += [f"## {section.heading[title_lang]}", ""]
        body = []
        for fact in section.facts:
            st = statement_for(fact, lang)
            if st:
                body.append(st)
        if prose and prose.get(section.id):
            body = [prose[section.id]]
        lines += [" ".join(body), ""]
    lines += [_CONTACT[title_lang], ""]
    text = "\n".join(lines)
    if topic.eastern_digits:
        head, sep, rest = text.partition("---\n#")  # keep front matter digits Western
        text = head + sep + to_eastern_digits(rest)
    return text
