"""Prompt construction for grounded answering and query rewriting.

The system prompt is STATIC (no per-request text), so vLLM's automatic prefix caching computes
it once. Per-request content follows in a fixed order (history -> sources -> question), which
also lets later turns of a conversation reuse the cached KV of earlier history.
"""
from __future__ import annotations

LANG_NAMES = {"ar": "Arabic (Modern Standard Arabic)", "en": "English"}

NOT_FOUND_TOKEN = "NOT_FOUND"
NOT_FOUND_MESSAGES = {
    "ar": "لم أجد إجابة لهذا السؤال في قاعدة المعرفة.",
    "en": "Not found in the knowledge bank.",
}
DEGRADED_MESSAGES = {
    "ar": "خدمة توليد الإجابات غير متاحة حاليًا. هذه أقرب المقاطع من قاعدة المعرفة.",
    "en": "Answer generation is unavailable right now. These are the closest knowledge-bank passages.",
}

ANSWER_SYSTEM_PROMPT = """You answer questions for Hams Home employees and customer-support agents using ONLY the numbered sources provided in the user message.
Rules:
1. Every sentence ends with the number(s) of the source(s) it relies on, like [1] or [1][3].
2. Copy numbers, prices, dates, durations, percentages, names and product codes exactly as written in the sources. Never compute or guess values that are not written.
3. Keep negations and conditions from the sources (for example "except", "not", "only if").
4. If the sources do not contain the answer, output exactly: NOT_FOUND
5. Answer in the language named in the user message. Keep product codes and brand names as written in the source.
6. At most 4 sentences. No preamble, no closing remarks."""

REWRITE_SYSTEM_PROMPT = """You rewrite the user's LAST message into one standalone search query for a company knowledge base.
Rules:
- Resolve pronouns and omissions using the conversation (e.g. "and how much is installation?" -> "How much is the installation fee for bedroom sets?").
- Write the query in the SAME language as the user's last message.
- Keep names, numbers, dates and product codes exactly.
- If the last message is already standalone, return it unchanged.
- Output only the query, nothing else. Never answer the question."""


def format_sources(contexts: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(contexts, start=1):
        meta = ", ".join(str(x) for x in (c.get("doc_id"), f"page {c['page']}" if c.get("page") else None,
                                           c.get("section")) if x)
        blocks.append(f"[{i}] ({meta})\n{c['text']}")
    return "\n".join(blocks)


def build_answer_messages(question: str, contexts: list[dict], language: str,
                          history: list[tuple[str, str]] | None = None) -> list[dict]:
    messages = [{"role": "system", "content": ANSWER_SYSTEM_PROMPT}]
    for user_q, answer in history or []:
        messages.append({"role": "user", "content": user_q})
        messages.append({"role": "assistant", "content": answer})
    user = (f"Answer language: {LANG_NAMES.get(language, 'English')}\n\n"
            f"Sources:\n{format_sources(contexts)}\nQuestion: {question}")
    messages.append({"role": "user", "content": user})
    return messages


def build_rewrite_messages(history: list[tuple[str, str]], query: str) -> list[dict]:
    convo = []
    for user_q, answer in history:
        convo.append(f"User: {user_q}")
        if answer:
            convo.append(f"Assistant: {answer}")
    content = "Conversation:\n" + "\n".join(convo) + f"\n\nLast user message: {query}\n\nStandalone query:"
    return [{"role": "system", "content": REWRITE_SYSTEM_PROMPT}, {"role": "user", "content": content}]
