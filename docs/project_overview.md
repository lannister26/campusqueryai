# CampusQuery AI Project Overview

CampusQuery AI is a document-grounded college FAQ chatbot built as a portfolio-grade Streamlit project. It is designed for students, parents, admissions teams, and academic departments that need quick answers from uploaded institutional material.

## Product Flow

1. A user uploads PDF, TXT, or DOCX documents.
2. The loader extracts readable text and rejects unsupported or empty files.
3. Text is cleaned and split into chunks using LangChain text splitting.
4. Sentence Transformers generate embeddings for every chunk.
5. ChromaDB stores embeddings and supports similarity search.
6. The chatbot retrieves the best chunks for each question.
7. If `OPENAI_API_KEY` exists, the app generates a grounded natural-language response from retrieved context.
8. Without an API key, the app returns a local extractive answer from the retrieved chunks.
9. Every answer includes source references, chunk snippets, and a similarity-based confidence indicator.

## Main Modules

- `app.py`: Streamlit orchestration, navigation, upload flow, summary panel, chat UI, and knowledge-base views.
- `src/document_loader.py`: PDF, TXT, and DOCX extraction with friendly validation errors.
- `src/text_processor.py`: Cleaning and chunk generation.
- `src/vector_store.py`: Sentence Transformer embeddings plus ChromaDB retrieval.
- `src/chatbot.py`: RAG answer generation, OpenAI integration, local fallback, and source grounding.
- `src/summarizer.py`: Summary generation and structured extraction of dates, fees, courses, and contacts.
- `src/utils.py`: Shared constants, dataclasses, previews, signatures, and confidence formatting.

## Operational Notes

- The vector database is session-scoped for a simple Streamlit developer experience.
- Duplicate uploads are skipped using content signatures.
- The app intentionally prefers grounded refusal over fabricated answers.
- The sample FAQ file in `data/sample_docs/` lets reviewers test the full flow immediately.

