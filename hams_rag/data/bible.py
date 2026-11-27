"""World-bible schema, validation and helpers."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

_EASTERN = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def to_eastern_digits(text: str) -> str:
    """Western -> Eastern Arabic digits (and the Arabic thousands/decimal separators)."""
    import re

    text = re.sub(r"(?<=\d),(?=\d{3})", "٬", text)
    text = re.sub(r"(?<=\d)\.(?=\d)", "٫", text)
    return text.translate(_EASTERN)


class Fact(BaseModel):
    id: str
    match: list[str] = Field(default_factory=list)
    statement: dict[str, str]
    questions: dict[str, list[str]] = Field(default_factory=dict)
    answer: dict[str, str]
    followup: dict[str, str] = Field(default_factory=dict)

    @field_validator("answer")
    @classmethod
    def _bilingual(cls, v):
        if not {"ar", "en"} <= set(v):
            raise ValueError("answer needs both 'ar' and 'en'")
        return v


class Section(BaseModel):
    id: str
    group: str
    heading: dict[str, str]
    facts: list[Fact]


class Topic(BaseModel):
    id: str
    doc_type: str
    language: str  # ar | en | mixed
    eastern_digits: bool = False
    source: str
    title: dict[str, str]
    sections: list[Section]

    @property
    def doc_id(self) -> str:
        return f"{self.id}_{self.language}"

    @property
    def base_language(self) -> str:
        """Mixed documents have an Arabic body: cross-lingual buckets treat them as Arabic."""
        return "en" if self.language == "en" else "ar"


class Bible(BaseModel):
    company: dict[str, str]
    topics: list[Topic]
    unanswerable: dict[str, list[str]] = Field(default_factory=dict)

    def facts(self) -> Iterator[tuple[Topic, Section, Fact]]:
        for t in self.topics:
            for s in t.sections:
                for f in s.facts:
                    yield t, s, f

    def siblings(self, topic: Topic, section: Section) -> list[Section]:
        """Confuser sections: same group, different section (designed hard negatives)."""
        return [s for s in topic.sections if s.group == section.group and s.id != section.id]

    def validate_unique(self) -> None:
        seen = set()
        for _, _, f in self.facts():
            if f.id in seen:
                raise ValueError(f"duplicate fact id {f.id}")
            seen.add(f.id)


def load_bible(path: Path) -> Bible:
    bible = Bible(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    bible.validate_unique()
    return bible


def statement_for(fact: Fact, language: str) -> str | None:
    if language == "mixed":
        return fact.statement.get("mixed") or fact.statement.get("ar")
    return fact.statement.get(language)
