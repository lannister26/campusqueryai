from __future__ import annotations

import os
import re

from openai import OpenAI

from .utils import (
    DEFAULT_OPENAI_MODEL,
    ChunkRecord,
    SummaryPayload,
    deduplicate_preserve_order,
    excerpt,
)


class DocumentSummarizer:
    def __init__(self) -> None:
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip()
        self.client = OpenAI(api_key=self.api_key) if self.api_key else None

    def summarize(self, chunks: list[ChunkRecord]) -> SummaryPayload:
        if not chunks:
            return SummaryPayload(
                overview="No indexed document content is available yet.",
                key_points=[],
                important_dates=[],
                courses_programs=[],
                fees=[],
                contacts=[],
                mode="No data",
            )

        merged_text = "\n\n".join(chunk.text for chunk in chunks)
        local_summary = self._local_summary(merged_text)
        overview = local_summary["overview"]
        mode = "Local extractive summary"

        if self.client:
            generated_overview = self._openai_overview(merged_text)
            if generated_overview:
                overview = generated_overview
                mode = "OpenAI grounded summary"

        return SummaryPayload(
            overview=overview,
            key_points=local_summary["key_points"],
            important_dates=local_summary["important_dates"],
            courses_programs=local_summary["courses_programs"],
            fees=local_summary["fees"],
            contacts=local_summary["contacts"],
            mode=mode,
        )

    def _openai_overview(self, merged_text: str) -> str:
        if not self.client:
            return ""

        context = excerpt(merged_text, limit=12000)
        prompt = f"""
Create a concise executive summary of the uploaded college documents.

Use only the provided document text.
Cover:
- Major topics and key points
- Important dates if present
- Programs or courses if present
- Fees if present
- Contact details if present

If a category is absent, say it was not found in the uploaded documents.

Document text:
{context}
""".strip()

        try:
            response = self.client.responses.create(
                model=self.model,
                input=prompt,
            )
            return str(getattr(response, "output_text", "") or "").strip()
        except Exception:
            return ""

    def _local_summary(self, merged_text: str) -> dict[str, object]:
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", merged_text)
            if len(sentence.strip()) >= 28
        ]

        keyword_groups = {
            "key_points": (
                "admission",
                "eligibility",
                "course",
                "program",
                "exam",
                "facility",
                "scholarship",
                "department",
                "hostel",
            ),
            "important_dates": (
                "deadline",
                "date",
                "starts",
                "conducted",
                "schedule",
                "semester",
            ),
            "courses_programs": (
                "course",
                "program",
                "b.tech",
                "bsc",
                "mba",
                "mca",
                "degree",
                "department",
            ),
            "fees": (
                "fee",
                "fees",
                "tuition",
                "inr",
                "rs.",
                "rupees",
                "payment",
            ),
            "contacts": (
                "contact",
                "email",
                "phone",
                "helpline",
                "office",
                "admissions@",
            ),
        }

        extracted: dict[str, list[str]] = {}
        for section, terms in keyword_groups.items():
            matches = [
                excerpt(sentence, limit=220)
                for sentence in sentences
                if any(term in sentence.lower() for term in terms)
            ]
            extracted[section] = deduplicate_preserve_order(matches)[:5]

        explicit_dates = [
            excerpt(sentence, limit=220)
            for sentence in sentences
            if re.search(
                r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
                r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
                sentence,
                flags=re.IGNORECASE,
            )
        ]
        extracted["important_dates"] = deduplicate_preserve_order(
            explicit_dates + extracted["important_dates"]
        )[:5]

        overview_parts = extracted["key_points"][:2] or [
            excerpt(sentences[0], limit=220)
        ]
        overview = " ".join(overview_parts)

        return {
            "overview": overview,
            "key_points": extracted["key_points"],
            "important_dates": extracted["important_dates"],
            "courses_programs": extracted["courses_programs"],
            "fees": extracted["fees"],
            "contacts": extracted["contacts"],
        }

