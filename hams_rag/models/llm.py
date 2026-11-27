"""LLM backends (generator and rewriter share this interface).

* ``OpenAICompatLLM``: any OpenAI-compatible server. In this project that is vLLM serving
  Qwen3 (+ LoRA adapters). Streams with server-sent events, and disables Qwen3 "thinking"
  through ``chat_template_kwargs`` (thinking tokens would cost seconds of latency).
* ``ExtractiveMockLLM``: deterministic CPU stand-in. It returns the source sentence with the
  highest query overlap and its citation, or NOT_FOUND. Lets the full Smart/Interactive
  pipeline, the API, and the benchmarks run in tests without a GPU.
"""
from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from typing import Protocol

import httpx

from ..text.analyzer import analyze

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class LLM(Protocol):
    model_id: str

    def stream_chat(self, messages: list[dict], max_tokens: int, temperature: float) -> AsyncIterator[str]: ...

    async def complete(self, messages: list[dict], max_tokens: int, temperature: float) -> str: ...


class OpenAICompatLLM:
    def __init__(self, url: str, model: str, api_key: str = "EMPTY", timeout_s: float = 30.0,
                 enable_thinking: bool = False):
        self.model_id = model
        self._url = url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._timeout = timeout_s
        self._thinking = enable_thinking
        self._client: httpx.AsyncClient | None = None

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
            self._client = httpx.AsyncClient(timeout=self._timeout, limits=limits)
        return self._client

    def _body(self, messages, max_tokens, temperature, stream) -> dict:
        return {
            "model": self.model_id, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "stream": stream,
            "chat_template_kwargs": {"enable_thinking": self._thinking},
        }

    async def stream_chat(self, messages, max_tokens, temperature) -> AsyncIterator[str]:
        body = self._body(messages, max_tokens, temperature, stream=True)
        async with self._http().stream("POST", self._url, json=body, headers=self._headers) as resp:
            resp.raise_for_status()
            in_think = False
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                delta = json.loads(data)["choices"][0].get("delta", {}).get("content") or ""
                # Defensive: drop any <think> block if a template still emits one.
                if "<think>" in delta:
                    in_think = True
                if in_think:
                    if "</think>" in delta:
                        in_think = False
                        delta = delta.split("</think>", 1)[1]
                    else:
                        continue
                if delta:
                    yield delta

    async def complete(self, messages, max_tokens, temperature) -> str:
        resp = await self._http().post(self._url, json=self._body(messages, max_tokens, temperature, False),
                                       headers=self._headers)
        resp.raise_for_status()
        return _THINK_RE.sub("", resp.json()["choices"][0]["message"]["content"] or "").strip()


_SOURCE_RE = re.compile(r"^\[(\d+)\] \(.*?\)\n(.*?)(?=\n\[\d+\] \(|\nQuestion:|\Z)", re.DOTALL | re.MULTILINE)
_QUESTION_RE = re.compile(r"Question:\s*(.*)\Z", re.DOTALL)
_SENT_RE = re.compile(r"(?<=[.!?\u061F])\s+|\n+")


class ExtractiveMockLLM:
    model_id = "extractive-mock"

    def __init__(self, min_overlap: float = 0.34, token_delay_s: float = 0.0):
        self.min_overlap = min_overlap
        self.delay = token_delay_s

    def _answer(self, messages: list[dict]) -> str:
        prompt = messages[-1]["content"]
        q_match = _QUESTION_RE.search(prompt)
        question = q_match.group(1).strip() if q_match else prompt
        wanted = set(analyze(question).stems) | set(analyze(question).codes)
        best, best_score, best_id = "", 0.0, None
        for m in _SOURCE_RE.finditer(prompt):
            for sent in _SENT_RE.split(m.group(2)):
                a = analyze(sent)
                have = set(a.stems) | set(a.codes)
                score = len(wanted & have) / max(1, len(wanted))
                if score > best_score:
                    best, best_score, best_id = sent.strip(), score, m.group(1)
        if best_id is None or best_score < self.min_overlap:
            return "NOT_FOUND"
        return f"{best} [{best_id}]"

    async def stream_chat(self, messages, max_tokens, temperature) -> AsyncIterator[str]:
        text = self._answer(messages)
        for i, tok in enumerate(text.split(" ")):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield tok if i == 0 else " " + tok

    async def complete(self, messages, max_tokens, temperature) -> str:
        return self._answer(messages)
