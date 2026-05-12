# CampusQuery AI

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-Document_QA-0F766E?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Search-6B7280?style=for-the-badge)
![OpenAI Ready](https://img.shields.io/badge/OpenAI-Optional-111827?style=for-the-badge&logo=openai&logoColor=white)

**An AI-powered College FAQ Chatbot that answers questions from uploaded campus documents using Retrieval-Augmented Generation.**

[Features](#features) | [Tech Stack](#tech-stack) | [Architecture](#architecture) | [Setup](#setup) | [How to Test](#how-to-test) | [License](#license) | [Author](#author)

</div>

---

## Overview

CampusQuery AI is a clean, portfolio-ready chatbot application for colleges and educational institutes. Users can upload college-related documents such as admission brochures, fee structures, exam notices, department documents, course files, and FAQ sheets. The app builds a searchable knowledge base and answers questions only from the uploaded content.

It is designed for:

- Students looking for quick answers about courses, exams, fees, and facilities
- Parents checking eligibility, admission steps, scholarships, and contact details
- College staff who need a fast document-based FAQ assistant
- Portfolio reviewers who want to see practical AI, NLP, RAG, and Streamlit skills

---

## Key Capabilities

| Capability | What It Does |
| --- | --- |
| Document Upload | Supports multiple PDF, TXT, and DOCX files |
| Text Extraction | Extracts and cleans readable document text |
| RAG Pipeline | Splits text into chunks, embeds them, and retrieves relevant context |
| Vector Search | Uses ChromaDB with Sentence Transformers embeddings |
| Grounded Answers | Answers from uploaded documents and avoids unsupported claims |
| Source References | Shows source document names, chunk references, snippets, and similarity scores |
| OpenAI Support | Uses OpenAI for final answer generation when an API key is available |
| Local Fallback | Works without an OpenAI key using local retrieval-based answers |
| Document Summary | Generates key points, dates, courses, fees, and contact highlights |
| Knowledge Base View | Displays uploaded files, chunk counts, previews, and reset controls |
| Chat History | Keeps session chat history and supports transcript download |

---

## Features

### Polished Streamlit Interface

- Professional landing page with clear project branding
- Sidebar navigation for Home, Knowledge Base, and Project Guide
- Upload panel, document status panel, summary section, and chat area
- Suggested question buttons after documents are indexed
- Clean spacing, readable layout, and custom UI styling

### Document Processing

- Upload multiple files at once
- Supported formats: `PDF`, `TXT`, `DOCX`
- Handles empty files, unsupported types, extraction failures, and duplicate uploads
- Uses PyMuPDF for PDF extraction and python-docx for DOCX extraction

### Retrieval-Augmented Chatbot

The chatbot can answer questions such as:

- What courses are available?
- What is the admission process?
- What are the eligibility criteria?
- What are the fees?
- When are exams conducted?
- Which department handles AI or IT?
- Are scholarships available?
- What facilities are mentioned?

If the answer is not present in the uploaded documents, the chatbot responds:

```text
I could not find this information in the uploaded documents.
```

### Source Grounding

Each answer can include:

- Source document name
- Chunk reference
- Relevant extracted snippet
- Similarity-based confidence note
- Top retrieved chunks for transparency

---

## Tech Stack

| Layer | Tools |
| --- | --- |
| Frontend | Streamlit |
| Language | Python |
| RAG Utilities | LangChain text splitters |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| PDF Processing | PyMuPDF |
| DOCX Processing | python-docx |
| LLM Integration | OpenAI Python SDK |
| Data Utilities | Pandas |
| Configuration | python-dotenv |

---

## Architecture

```mermaid
flowchart LR
    A["College Documents<br/>PDF, TXT, DOCX"] --> B["Text Extraction"]
    B --> C["Text Cleaning"]
    C --> D["Chunking"]
    D --> E["Sentence Transformer<br/>Embeddings"]
    E --> F["ChromaDB<br/>Vector Store"]
    G["User Question"] --> H["Semantic Retrieval"]
    F --> H
    H --> I{"OpenAI API Key?"}
    I -->|Available| J["Grounded LLM Answer"]
    I -->|Missing| K["Local Retrieval Fallback"]
    J --> L["Answer + Sources + Confidence"]
    K --> L
```

---

## Project Structure

```text
campusqueryai/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .env.example
|-- .gitignore
|
|-- src/
|   |-- __init__.py
|   |-- document_loader.py
|   |-- text_processor.py
|   |-- vector_store.py
|   |-- chatbot.py
|   |-- summarizer.py
|   `-- utils.py
|
|-- data/
|   `-- sample_docs/
|       `-- sample_college_faq.txt
|
|-- assets/
|   `-- screenshots/
|       `-- .gitkeep
|
`-- docs/
    `-- project_overview.md
```

---

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/lannister26/campusqueryai.git
cd campusqueryai
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate
```

```bash
# macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the App

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in your terminal.

---

## OpenAI Configuration

OpenAI is optional. The app works without an API key using local retrieval fallback.

To enable OpenAI-powered answer generation, create a `.env` file:

```bash
copy .env.example .env
```

Add your API key:

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

When `OPENAI_API_KEY` is present, CampusQuery AI uses OpenAI to generate cleaner final answers from retrieved document chunks. When it is missing, the app still retrieves relevant chunks and produces local grounded answers.

---

## How to Test

A sample college FAQ is included at:

```text
data/sample_docs/sample_college_faq.txt
```

Test flow:

1. Run the Streamlit app.
2. Click `Load sample FAQ`.
3. Ask one of these questions:
   - `What is the admission process?`
   - `What courses are mentioned?`
   - `What fees are mentioned?`
   - `Are scholarships available?`
   - `What contact information is available?`
4. Expand `Sources and grounded evidence` to inspect the supporting document chunks.

---

## Screenshots

Add screenshots after running the app:

| Home | Chat | Knowledge Base |
| --- | --- | --- |
| `assets/screenshots/home.png` | `assets/screenshots/chat.png` | `assets/screenshots/knowledge-base.png` |

---

## Why This Project Stands Out

CampusQuery AI is more than a basic chatbot. It demonstrates a complete AI document assistant workflow:

- Document ingestion from real-world file formats
- Text cleaning and chunking for retrieval
- Embedding generation with Sentence Transformers
- Vector search with ChromaDB
- Retrieval-grounded answer generation
- Source transparency and confidence scoring
- Local fallback behavior without paid APIs
- Streamlit UI design suitable for a portfolio project

---

## Future Improvements

- Persistent disk-backed ChromaDB storage
- OCR support for scanned PDFs
- User authentication for admin-only document management
- Department-wise filtering
- Exportable PDF chat reports
- Streamlit Cloud or Docker deployment
- Automated evaluation set for RAG answer quality
- Highlight exact source lines inside retrieved document chunks

---

## License

This project is released under the [MIT License](LICENSE).

---

## Author

**Harsh Patil**

- GitHub: [lannister26](https://github.com/lannister26)
- LinkedIn: [Harsh Patil](https://www.linkedin.com/in/harsh-patil-476435207)

---

## Repository

GitHub Repository: [https://github.com/lannister26/campusqueryai](https://github.com/lannister26/campusqueryai)
