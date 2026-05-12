from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .utils import ChunkRecord, LoadedDocument, normalize_whitespace


def build_chunks(
    documents: list[LoadedDocument],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[ChunkRecord]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    source_documents: list[Document] = []
    for document in documents:
        cleaned_text = normalize_whitespace(document.text)
        if not cleaned_text:
            continue
        source_documents.append(
            Document(
                page_content=cleaned_text,
                metadata={
                    "source": document.file_name,
                    "file_type": document.file_type,
                    "page_count": document.page_count or 0,
                },
            )
        )

    split_documents = splitter.split_documents(source_documents)
    source_counters: defaultdict[str, int] = defaultdict(int)
    chunks: list[ChunkRecord] = []

    for split_document in split_documents:
        source = str(split_document.metadata["source"])
        source_counters[source] += 1
        chunk_index = source_counters[source]
        chunk_text = normalize_whitespace(split_document.page_content)
        chunk_id = hashlib.sha1(
            f"{source}:{chunk_index}:{chunk_text}".encode("utf-8")
        ).hexdigest()

        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                text=chunk_text,
                metadata={
                    "source": source,
                    "file_type": split_document.metadata.get("file_type", "Unknown"),
                    "page_count": int(split_document.metadata.get("page_count", 0)),
                    "chunk_index": chunk_index,
                    "character_count": len(chunk_text),
                },
            )
        )

    return chunks


def count_chunks_by_source(chunks: list[ChunkRecord]) -> dict[str, int]:
    counts = Counter(str(chunk.metadata["source"]) for chunk in chunks)
    return dict(counts)

