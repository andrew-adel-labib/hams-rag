"""Teacher LLM client for synthetic data generation (OpenAI-compatible; vLLM recommended).

Recommended teachers (open weights): Qwen3-32B-AWQ on an L4/A100, Qwen3-14B-AWQ on a free
Kaggle 2xT4 (tensor-parallel 2). Requests run concurrently (vLLM batches them). Every call
asks for JSON, is parsed defensively and retried; failures are counted, never silently
swallowed into the dataset.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

_JSON_RE = re.compile(r"(\{.*\}|\[.*\])", re.DOTALL)


class Teacher:
    def __init__(self, url: str, model: str, api_key: str = "EMPTY", temperature: float = 0.7,
                 max_tokens: int = 2048, concurrency: int = 16, retries: int = 3):
        self.url = url.rstrip("/") + "/chat/completions"
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.concurrency, self.retries = concurrency, retries
        self._client = httpx.Client(timeout=300, headers={"Authorization": f"Bearer {api_key}"})
        self.failures = 0

    def chat(self, system: str, user: str, temperature: float | None = None) -> str:
        body = {"model": self.model, "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": self.max_tokens, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        for attempt in range(self.retries):
            try:
                r = self._client.post(self.url, json=body)
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"] or ""
                return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
            except Exception:
                time.sleep(2 ** attempt)
        self.failures += 1
        return ""

    def json(self, system: str, user: str, validate: Callable[[Any], bool] = lambda x: True,
             temperature: float | None = None) -> Any:
        for _ in range(self.retries):
            text = self.chat(system, user, temperature)
            m = _JSON_RE.search(text)
            if not m:
                continue
            try:
                data = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            if validate(data):
                return data
        self.failures += 1
        return None

    def map(self, fn: Callable, items: list) -> list:
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(fn, items))


# ---------------------------------------------------------------------------- prompts
SYS_DATA = ("You generate realistic enterprise knowledge-base content and search queries for a Saudi "
            "furniture retailer. Follow the instructions exactly and output only valid JSON.")

PROMPT_SECTION_PROSE = """Write the body of the section "{heading}" of the internal document "{title}".
Language: {language_name}. {mixed_rule}
You MUST include every fact below verbatim in meaning, with numbers, prices, dates, names and codes exactly as given:
{facts}
Write 2-4 natural sentences in the style of a {doc_type} document. Do not add any other numbers, prices or policies.
Return JSON: {{"text": "..."}}"""

PROMPT_QUERIES = """Here is a passage from a company knowledge base:
<<<
{passage}
>>>
Write search queries that employees or customer-support agents would type, each answerable from this passage alone.
Return a JSON list of objects {{"query": str, "language": "ar"|"en"|"mixed"|"dialect", "type": "keyword"|"natural"|"long"|"numeric"}} with:
- 2 Arabic (MSA) natural questions, 1 Arabic keyword query,
- 2 English natural questions, 1 English keyword query,
- 1 long realistic question (25+ words, a customer situation) in {long_lang},
- 1 code-switched question (Arabic with English terms like "pricing", "SLA", product names),
- 1 Saudi-dialect Arabic question,
- 1 question that needs a number, price, date or duration from the passage (any language).
Paraphrase: do not copy long phrases from the passage."""

PROMPT_ANSWERABLE = """Passage:
<<<
{passage}
>>>
Question: {query}
Can the question be fully answered using ONLY this passage? Return JSON {{"answerable": true|false}}."""

PROMPT_TRANSLATE = """Translate this search query into {target}. Keep product codes, numbers and brand names unchanged. Return JSON {{"query": "..."}}.
Query: {query}"""

PROMPT_PARAPHRASE = """Paraphrase this search query in the same language ({language}) with different wording and the same meaning. Keep numbers and codes. Return JSON {{"query": "..."}}.
Query: {query}"""

PROMPT_REFERENCE = """Write the reference answer to the question using ONLY the sources. Answer in {language_name}, at most 3 sentences, end each sentence with [n] citations, copy numbers exactly. If the sources do not answer it, return NOT_FOUND.
Sources:
{sources}
Question: {question}
Return JSON {{"answer": "..."}}"""
