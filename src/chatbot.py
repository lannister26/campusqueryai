from __future__ import annotations

import os
import re

from openai import OpenAI

from .utils import (
    DEFAULT_OPENAI_MODEL,
    NOT_FOUND_MESSAGE,
    AnswerPayload,
    SearchResult,
    excerpt,
    format_confidence,
)
from .vector_store import CampusVectorStore, VectorStoreError


class CampusChatbot:
    def __init__(self, vector_store: CampusVectorStore) -> None:
        self.vector_store = vector_store
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip()
        self.client = OpenAI(api_key=self.api_key) if self.api_key else None

    def answer_question(
        self,
        question: str,
        top_k: int = 4,
        minimum_similarity: float = 0.30,
    ) -> AnswerPayload:
        try:
            results = self.vector_store.search(question, top_k=top_k)
        except VectorStoreError:
            return AnswerPayload(answer=NOT_FOUND_MESSAGE)

        if not results:
            return AnswerPayload(answer=NOT_FOUND_MESSAGE)

        top_similarity = results[0].similarity
        if top_similarity < minimum_similarity:
            return AnswerPayload(
                answer=NOT_FOUND_MESSAGE,
                confidence_label=format_confidence(top_similarity),
                confidence_score=top_similarity,
                retrieved_chunks=results,
            )

        grounded_results = [
            result
            for result in results
            if result.similarity >= max(minimum_similarity - 0.08, 0.0)
        ]
        if not grounded_results:
            grounded_results = results[:1]

        answer = ""
        mode = "Local retrieval fallback"
        if self.client:
            answer = self._answer_with_openai(question, grounded_results)
            mode = "OpenAI grounded answer"

        if not answer:
            answer = self._local_grounded_answer(question, grounded_results)
            mode = "Local retrieval fallback"

        if not answer.strip():
            answer = NOT_FOUND_MESSAGE

        if NOT_FOUND_MESSAGE.lower() in answer.lower():
            answer = NOT_FOUND_MESSAGE

        return AnswerPayload(
            answer=answer,
            sources=self._build_sources(grounded_results),
            confidence_label=format_confidence(top_similarity),
            confidence_score=top_similarity,
            mode=mode,
            retrieved_chunks=results,
        )

    def _answer_with_openai(
        self,
        question: str,
        results: list[SearchResult],
    ) -> str:
        if not self.client:
            return ""

        context = "\n\n".join(
            (
                f"Source: {result.metadata.get('source', 'Unknown')}\n"
                f"Chunk: {result.metadata.get('chunk_index', '?')}\n"
                f"Similarity: {result.similarity:.2f}\n"
                f"Text: {result.text}"
            )
            for result in results
        )
        prompt = f"""
You are CampusQuery AI, a retrieval-grounded college FAQ assistant.

Answer the user using only the context below.
- Do not invent college policies, prices, dates, facilities, or contact details.
- If the context does not contain enough information, respond exactly with:
  "{NOT_FOUND_MESSAGE}"
- Keep the answer concise, specific, and helpful.

Question:
{question}

Context:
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

    def _local_grounded_answer(
        self,
        question: str,
        results: list[SearchResult],
    ) -> str:
        section_answer = _extract_relevant_section(question, results)
        if section_answer:
            return section_answer

        question_terms = _keyword_set(question)
        scored_sentences: list[tuple[float, str]] = []

        for result in results:
            for sentence in re.split(r"(?<=[.!?])\s+", result.text):
                cleaned_sentence = sentence.strip()
                if len(cleaned_sentence) < 24:
                    continue
                overlap = len(question_terms & _keyword_set(cleaned_sentence))
                if overlap == 0 and question_terms:
                    continue
                score = overlap + result.similarity
                scored_sentences.append((score, cleaned_sentence))

        if scored_sentences:
            scored_sentences.sort(key=lambda item: item[0], reverse=True)
            chosen: list[str] = []
            seen: set[str] = set()
            for _, sentence in scored_sentences:
                normalized = sentence.lower()
                if normalized in seen:
                    continue
                chosen.append(sentence)
                seen.add(normalized)
                if len(chosen) == 3:
                    break
            return " ".join(chosen)

        if results:
            return excerpt(results[0].text, limit=560)

        return NOT_FOUND_MESSAGE

    def _build_sources(self, results: list[SearchResult]) -> list[dict[str, object]]:
        sources: list[dict[str, object]] = []
        for result in results[:3]:
            sources.append(
                {
                    "document_name": result.metadata.get("source", "Unknown document"),
                    "chunk_reference": f"Chunk {result.metadata.get('chunk_index', '?')}",
                    "snippet": excerpt(result.text, limit=260),
                    "similarity": round(result.similarity, 3),
                }
            )
        return sources


def _keyword_set(text: str) -> set[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "for",
        "from",
        "how",
        "in",
        "is",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "when",
        "which",
        "who",
        "with",
    }
    words = re.findall(r"[A-Za-z0-9]+", text.lower())
    return {word for word in words if len(word) > 2 and word not in stopwords}


def _extract_relevant_section(question: str, results: list[SearchResult]) -> str:
    question_lower = question.lower()
    heading_map = {
        "admission": ["admissions", "admission process", "how to apply"],
        "apply": ["admissions", "admission process", "how to apply"],
        "eligibility": ["eligibility", "eligibility criteria"],
        "criteria": ["eligibility", "eligibility criteria"],
        "course": ["courses and departments", "courses", "programs"],
        "program": ["courses and departments", "courses", "programs"],
        "department": ["courses and departments", "departments"],
        "fees": ["fees", "fee structure"],
        "fee": ["fees", "fee structure"],
        "exam": ["examinations", "exams", "exam process"],
        "facilities": ["facilities", "campus facilities"],
        "facility": ["facilities", "campus facilities"],
        "scholarship": ["scholarships", "scholarship"],
        "documents": ["required documents", "documents required"],
        "document": ["required documents", "documents required"],
        "contact": ["contact information", "contact details"],
        "email": ["contact information", "contact details"],
        "phone": ["contact information", "contact details"],
    }

    target_headings: list[str] = []
    for trigger, headings in heading_map.items():
        if trigger in question_lower:
            target_headings.extend(headings)

    if not target_headings:
        return ""

    all_known_headings = {
        "admissions",
        "admission process",
        "how to apply",
        "eligibility",
        "eligibility criteria",
        "courses and departments",
        "courses",
        "programs",
        "departments",
        "fees",
        "fee structure",
        "examinations",
        "exams",
        "exam process",
        "facilities",
        "campus facilities",
        "scholarships",
        "scholarship",
        "required documents",
        "documents required",
        "contact information",
        "contact details",
    }
    target_set = {heading.lower() for heading in target_headings}

    for result in results:
        lines = [line.strip() for line in result.text.splitlines()]
        for index, line in enumerate(lines):
            normalized_line = line.lower().rstrip(":")
            if normalized_line not in target_set:
                continue

            section_lines = [line]
            for next_line in lines[index + 1 :]:
                normalized_next = next_line.lower().rstrip(":")
                if normalized_next in all_known_headings and section_lines:
                    break
                if next_line:
                    section_lines.append(next_line)

            section_text = " ".join(section_lines).strip()
            if len(section_text) >= 32:
                return excerpt(section_text, limit=650)

    return ""
