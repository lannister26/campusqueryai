from __future__ import annotations

from collections import Counter

import chromadb
from sentence_transformers import SentenceTransformer

from .utils import ChunkRecord, SearchResult


class VectorStoreError(RuntimeError):
    """Raised when the vector database cannot index or query data."""


class CampusVectorStore:
    def __init__(
        self,
        embedding_model: SentenceTransformer,
        collection_name: str = "campusquery_documents",
    ) -> None:
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.client = chromadb.Client()
        self.collection = self._create_collection()
        self._chunks: list[ChunkRecord] = []

    def _create_collection(self):
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def document_count(self) -> int:
        return len({str(chunk.metadata["source"]) for chunk in self._chunks})

    @property
    def all_chunks(self) -> list[ChunkRecord]:
        return list(self._chunks)

    def add_chunks(self, chunks: list[ChunkRecord]) -> int:
        if not chunks:
            return 0

        try:
            embeddings = self.embedding_model.encode(
                [chunk.text for chunk in chunks],
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()
            self.collection.add(
                ids=[chunk.chunk_id for chunk in chunks],
                documents=[chunk.text for chunk in chunks],
                metadatas=[chunk.metadata for chunk in chunks],
                embeddings=embeddings,
            )
        except Exception as exc:  # pragma: no cover - dependency/runtime-specific failures
            raise VectorStoreError(f"Vector indexing failed: {exc}") from exc

        self._chunks.extend(chunks)
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        if not query.strip() or not self._chunks:
            return []

        try:
            query_embedding = self.embedding_model.encode(
                [query],
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()
            raw_results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=min(top_k, len(self._chunks)),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:  # pragma: no cover - dependency/runtime-specific failures
            raise VectorStoreError(f"Vector search failed: {exc}") from exc

        documents = (raw_results.get("documents") or [[]])[0]
        metadatas = (raw_results.get("metadatas") or [[]])[0]
        distances = (raw_results.get("distances") or [[]])[0]

        matches: list[SearchResult] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            numeric_distance = float(distance)
            similarity = max(0.0, min(1.0, 1.0 - numeric_distance))
            matches.append(
                SearchResult(
                    text=str(document),
                    metadata=dict(metadata or {}),
                    distance=numeric_distance,
                    similarity=similarity,
                )
            )

        return matches

    def source_statistics(self) -> dict[str, int]:
        counts = Counter(str(chunk.metadata["source"]) for chunk in self._chunks)
        return dict(counts)

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self._create_collection()
        self._chunks.clear()

