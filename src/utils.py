from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

APP_NAME = "CampusQuery AI"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
NOT_FOUND_MESSAGE = "I could not find this information in the uploaded documents."
NO_DOCUMENTS_MESSAGE = "Please upload at least one supported document before asking questions."


@dataclass
class LoadedDocument:
    file_name: str
    text: str
    file_type: str
    file_size_bytes: int
    page_count: int | None = None


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: dict[str, Any]


@dataclass
class SearchResult:
    text: str
    metadata: dict[str, Any]
    distance: float
    similarity: float


@dataclass
class AnswerPayload:
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    confidence_label: str = "Low"
    confidence_score: float = 0.0
    mode: str = "Local retrieval fallback"
    retrieved_chunks: list[SearchResult] = field(default_factory=list)


@dataclass
class SummaryPayload:
    overview: str
    key_points: list[str]
    important_dates: list[str]
    courses_programs: list[str]
    fees: list[str]
    contacts: list[str]
    mode: str


def normalize_whitespace(text: str) -> str:
    """Clean whitespace while keeping useful paragraph boundaries."""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    cleaned_lines: list[str] = []
    previous_blank = False
    for line in lines:
        if line:
            cleaned_lines.append(line)
            previous_blank = False
        elif not previous_blank:
            cleaned_lines.append("")
            previous_blank = True

    return "\n".join(cleaned_lines).strip()


def build_preview(text: str, limit: int = 320) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def file_signature(file_name: str, file_bytes: bytes) -> str:
    digest = hashlib.sha256(file_bytes).hexdigest()
    return f"{file_name}:{digest}"


def format_confidence(score: float) -> str:
    if score >= 0.65:
        return "High"
    if score >= 0.32:
        return "Medium"
    return "Low"


def deduplicate_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        normalized = item.strip()
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(normalized)
    return ordered


def excerpt(text: str, limit: int = 420) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."
