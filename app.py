from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from src.chatbot import CampusChatbot
from src.document_loader import DocumentExtractionError, load_file_bytes
from src.summarizer import DocumentSummarizer
from src.text_processor import build_chunks, count_chunks_by_source
from src.utils import (
    APP_NAME,
    DEFAULT_EMBEDDING_MODEL,
    NO_DOCUMENTS_MESSAGE,
    AnswerPayload,
    LoadedDocument,
    SummaryPayload,
    build_preview,
    file_signature,
)
from src.vector_store import CampusVectorStore, VectorStoreError

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_DOC_PATH = PROJECT_ROOT / "data" / "sample_docs" / "sample_college_faq.txt"
SUGGESTED_QUESTIONS = [
    "Summarize this document.",
    "What are the important dates?",
    "What is the admission process?",
    "What courses are mentioned?",
    "What fees are mentioned?",
    "What documents are required?",
    "What contact information is available?",
]

load_dotenv()

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def load_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def apply_theme() -> None:
    st.markdown(
        """
        <style>
            :root {
                --cq-bg: #f5f7fb;
                --cq-surface: #ffffff;
                --cq-border: #d9e2ec;
                --cq-text: #17212b;
                --cq-muted: #566573;
                --cq-accent: #0f766e;
                --cq-accent-soft: #dff5f2;
                --cq-warm: #b45309;
                --cq-warm-soft: #fff3df;
            }

            .stApp {
                background: var(--cq-bg);
                color: var(--cq-text);
            }

            .block-container {
                padding-top: 1.7rem;
                padding-bottom: 2.5rem;
                max-width: 1280px;
            }

            .cq-hero {
                padding: 1.4rem 1.5rem;
                border: 1px solid var(--cq-border);
                border-radius: 8px;
                background: var(--cq-surface);
                margin-bottom: 1rem;
            }

            .cq-hero h1 {
                margin: 0 0 0.35rem 0;
                color: var(--cq-text);
                font-size: 2.2rem;
                line-height: 1.1;
                letter-spacing: 0;
            }

            .cq-hero p {
                margin: 0;
                color: var(--cq-muted);
                font-size: 1rem;
                line-height: 1.55;
            }

            .cq-kicker {
                display: inline-flex;
                align-items: center;
                padding: 0.22rem 0.58rem;
                border-radius: 999px;
                border: 1px solid #b7e6df;
                background: var(--cq-accent-soft);
                color: var(--cq-accent);
                font-size: 0.78rem;
                font-weight: 700;
                margin-bottom: 0.75rem;
            }

            .cq-panel {
                padding: 1rem 1rem 0.95rem 1rem;
                background: var(--cq-surface);
                border: 1px solid var(--cq-border);
                border-radius: 8px;
                margin-bottom: 1rem;
            }

            .cq-panel h3 {
                margin-top: 0;
                margin-bottom: 0.35rem;
                font-size: 1.05rem;
                letter-spacing: 0;
            }

            .cq-panel p,
            .cq-panel li {
                color: var(--cq-muted);
                font-size: 0.94rem;
            }

            .cq-chip {
                display: inline-flex;
                align-items: center;
                border-radius: 999px;
                padding: 0.25rem 0.62rem;
                margin: 0.12rem 0.25rem 0.12rem 0;
                background: var(--cq-warm-soft);
                color: var(--cq-warm);
                border: 1px solid #f3d8ad;
                font-size: 0.78rem;
                font-weight: 700;
            }

            .cq-source {
                padding: 0.75rem 0.85rem;
                border-left: 4px solid var(--cq-accent);
                background: #f8fbfb;
                border-radius: 6px;
                margin: 0.55rem 0;
            }

            .cq-source strong {
                color: var(--cq-text);
            }

            .cq-small {
                color: var(--cq-muted);
                font-size: 0.84rem;
            }

            [data-testid="stSidebar"] {
                background: #eef3f8;
                border-right: 1px solid var(--cq-border);
            }

            [data-testid="stMetric"] {
                background: var(--cq-surface);
                border: 1px solid var(--cq-border);
                border-radius: 8px;
                padding: 0.85rem;
            }

            div.stButton > button,
            div.stDownloadButton > button {
                border-radius: 8px;
                min-height: 2.65rem;
                font-weight: 600;
            }

            div[data-testid="stChatMessage"] {
                border: 1px solid var(--cq-border);
                background: var(--cq-surface);
                border-radius: 8px;
                padding: 0.3rem 0.3rem 0.45rem 0.3rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_state() -> None:
    embedding_model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
    try:
        embedding_model = load_embedding_model(embedding_model_name)
    except Exception as exc:
        st.error(f"Embedding model initialization failed: {exc}")
        st.stop()

    if "vector_store" not in st.session_state:
        st.session_state.vector_store = CampusVectorStore(embedding_model)
    if "documents" not in st.session_state:
        st.session_state.documents: list[LoadedDocument] = []
    if "document_rows" not in st.session_state:
        st.session_state.document_rows: list[dict[str, object]] = []
    if "processed_signatures" not in st.session_state:
        st.session_state.processed_signatures: set[str] = set()
    if "messages" not in st.session_state:
        st.session_state.messages: list[dict[str, object]] = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = ""
    if "summary_payload" not in st.session_state:
        st.session_state.summary_payload: SummaryPayload | None = None
    if "last_upload_report" not in st.session_state:
        st.session_state.last_upload_report: list[dict[str, object]] = []


def runtime_mode_label() -> str:
    return "OpenAI + grounded RAG" if os.getenv("OPENAI_API_KEY", "").strip() else "Local retrieval fallback"


def runtime_mode_short() -> str:
    return "OpenAI RAG" if os.getenv("OPENAI_API_KEY", "").strip() else "Local"


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("## CampusQuery AI")
        st.caption("Document-grounded FAQ assistance for campus teams.")
        page = st.radio(
            "Navigation",
            ["Home", "Knowledge Base", "Project Guide"],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("### Runtime")
        st.info(runtime_mode_label())
        st.caption(
            "OpenAI is used only when `OPENAI_API_KEY` exists. The app still works without it."
        )
        st.divider()
        st.markdown("### Session")
        st.write(f"Documents indexed: **{st.session_state.vector_store.document_count}**")
        st.write(f"Chunks stored: **{st.session_state.vector_store.chunk_count}**")
        if st.session_state.messages:
            transcript = build_chat_transcript()
            st.download_button(
                "Download chat history",
                transcript,
                file_name="campusquery_chat_history.txt",
                mime="text/plain",
                use_container_width=True,
            )
    return page


def render_hero() -> None:
    st.markdown(
        """
        <section class="cq-hero">
            <div class="cq-kicker">AI-powered college knowledge assistant</div>
            <h1>CampusQuery AI</h1>
            <p>
                Upload admission brochures, fee sheets, FAQs, notices, and department documents.
                CampusQuery AI builds a grounded knowledge base and answers only from the indexed content.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_home() -> None:
    process_pending_prompt()
    render_hero()

    metric_cols = st.columns(3)
    metric_cols[0].metric("Indexed Documents", st.session_state.vector_store.document_count)
    metric_cols[1].metric("Knowledge Chunks", st.session_state.vector_store.chunk_count)
    metric_cols[2].metric("Answer Mode", runtime_mode_short())
    metric_cols[2].caption(runtime_mode_label())

    upload_col, status_col = st.columns([1.25, 1])
    with upload_col:
        st.markdown('<div class="cq-panel"><h3>Upload documents</h3>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Upload PDFs, text files, or DOCX documents",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            help="Upload multiple college-related documents and index them into the knowledge base.",
        )
        action_cols = st.columns(2)
        if action_cols[0].button("Index uploaded files", type="primary", use_container_width=True):
            payloads = [(uploaded_file.name, uploaded_file.getvalue()) for uploaded_file in uploaded_files]
            ingest_payloads(payloads)
            st.rerun()
        if action_cols[1].button("Load sample FAQ", use_container_width=True):
            if SAMPLE_DOC_PATH.exists():
                ingest_payloads([(SAMPLE_DOC_PATH.name, SAMPLE_DOC_PATH.read_bytes())])
                st.rerun()
            st.error("The bundled sample FAQ file could not be found.")
        st.markdown("</div>", unsafe_allow_html=True)

    with status_col:
        st.markdown('<div class="cq-panel"><h3>Document status</h3>', unsafe_allow_html=True)
        if st.session_state.last_upload_report:
            st.dataframe(
                pd.DataFrame(st.session_state.last_upload_report),
                use_container_width=True,
                hide_index=True,
            )
        elif st.session_state.document_rows:
            st.dataframe(
                pd.DataFrame(st.session_state.document_rows)[["File", "Chunks", "Status"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No documents have been indexed yet.")
        st.markdown("</div>", unsafe_allow_html=True)

    render_summary_panel()
    render_chat_panel()


def ingest_payloads(payloads: list[tuple[str, bytes]]) -> None:
    if not payloads:
        st.session_state.last_upload_report = [
            {"File": "No file selected", "Chunks": 0, "Status": "Nothing to index"}
        ]
        return

    loaded_documents: list[tuple[LoadedDocument, str]] = []
    report: list[dict[str, object]] = []

    for file_name, file_bytes in payloads:
        signature = file_signature(file_name, file_bytes)
        if signature in st.session_state.processed_signatures:
            report.append(
                {
                    "File": file_name,
                    "Chunks": 0,
                    "Status": "Skipped duplicate",
                }
            )
            continue

        try:
            document = load_file_bytes(file_name, file_bytes)
            loaded_documents.append((document, signature))
        except DocumentExtractionError as exc:
            report.append(
                {
                    "File": file_name,
                    "Chunks": 0,
                    "Status": str(exc),
                }
            )

    if not loaded_documents:
        st.session_state.last_upload_report = report
        return

    new_documents = [document for document, _ in loaded_documents]
    chunks = build_chunks(new_documents)
    if not chunks:
        for document, _ in loaded_documents:
            report.append(
                {
                    "File": document.file_name,
                    "Chunks": 0,
                    "Status": "No usable chunks were created",
                }
            )
        st.session_state.last_upload_report = report
        return

    try:
        st.session_state.vector_store.add_chunks(chunks)
    except VectorStoreError as exc:
        for document, _ in loaded_documents:
            report.append(
                {
                    "File": document.file_name,
                    "Chunks": 0,
                    "Status": str(exc),
                }
            )
        st.session_state.last_upload_report = report
        return

    chunk_counts = count_chunks_by_source(chunks)
    for document, signature in loaded_documents:
        chunk_count = chunk_counts.get(document.file_name, 0)
        st.session_state.documents.append(document)
        st.session_state.processed_signatures.add(signature)
        st.session_state.document_rows.append(
            {
                "File": document.file_name,
                "Type": document.file_type,
                "Chunks": chunk_count,
                "Characters": len(document.text),
                "Status": "Indexed",
            }
        )
        report.append(
            {
                "File": document.file_name,
                "Chunks": chunk_count,
                "Status": "Indexed",
            }
        )

    st.session_state.summary_payload = None
    st.session_state.last_upload_report = report


def render_summary_panel() -> None:
    st.markdown('<div class="cq-panel"><h3>Document summary</h3>', unsafe_allow_html=True)
    summary_cols = st.columns([1, 2.1])
    with summary_cols[0]:
        if st.button("Generate summary", use_container_width=True):
            if not st.session_state.vector_store.chunk_count:
                st.warning(NO_DOCUMENTS_MESSAGE)
            else:
                with st.spinner("Summarizing indexed documents..."):
                    summarizer = DocumentSummarizer()
                    st.session_state.summary_payload = summarizer.summarize(
                        st.session_state.vector_store.all_chunks
                    )
        st.caption("The summary remains grounded in uploaded content.")

    with summary_cols[1]:
        payload = st.session_state.summary_payload
        if payload:
            st.caption(payload.mode)
            st.markdown(payload.overview)
            render_summary_details(payload)
        else:
            st.info("Generate a concise overview of the current knowledge base.")
    st.markdown("</div>", unsafe_allow_html=True)


def render_summary_details(payload: SummaryPayload) -> None:
    tabs = st.tabs(["Key points", "Dates", "Programs", "Fees", "Contacts"])
    render_bullets(tabs[0], payload.key_points)
    render_bullets(tabs[1], payload.important_dates)
    render_bullets(tabs[2], payload.courses_programs)
    render_bullets(tabs[3], payload.fees)
    render_bullets(tabs[4], payload.contacts)


def render_bullets(container, items: list[str]) -> None:
    with container:
        if items:
            for item in items:
                st.markdown(f"- {item}")
        else:
            st.caption("Not found in the uploaded documents.")


def render_chat_panel() -> None:
    st.markdown('<div class="cq-panel"><h3>Ask CampusQuery AI</h3>', unsafe_allow_html=True)
    if st.session_state.vector_store.chunk_count:
        st.markdown("".join(f'<span class="cq-chip">{question}</span>' for question in SUGGESTED_QUESTIONS), unsafe_allow_html=True)
        suggestion_cols = st.columns(2)
        for index, question in enumerate(SUGGESTED_QUESTIONS):
            if suggestion_cols[index % 2].button(question, key=f"suggestion_{index}", use_container_width=True):
                st.session_state.pending_prompt = question
                st.rerun()
    else:
        st.info("Upload documents first, then ask college-specific questions here.")

    for message in st.session_state.messages:
        role = str(message["role"])
        with st.chat_message(role):
            st.markdown(str(message["content"]))
            if role == "assistant" and isinstance(message.get("payload"), AnswerPayload):
                render_answer_metadata(message["payload"])

    prompt = st.chat_input("Ask about admissions, fees, exams, departments, or facilities")
    if prompt:
        st.session_state.pending_prompt = prompt
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def process_pending_prompt() -> None:
    prompt = str(st.session_state.pending_prompt or "").strip()
    if not prompt:
        return

    st.session_state.pending_prompt = ""
    st.session_state.messages.append({"role": "user", "content": prompt})

    if not st.session_state.vector_store.chunk_count:
        payload = AnswerPayload(answer=NO_DOCUMENTS_MESSAGE)
    else:
        chatbot = CampusChatbot(st.session_state.vector_store)
        payload = chatbot.answer_question(prompt)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": payload.answer,
            "payload": payload,
        }
    )


def render_answer_metadata(payload: AnswerPayload) -> None:
    st.caption(
        f"{payload.mode} | Confidence: {payload.confidence_label} "
        f"({payload.confidence_score:.2f})"
    )

    if payload.sources:
        with st.expander("Sources and grounded evidence", expanded=False):
            for source in payload.sources:
                st.markdown(
                    f"""
                    <div class="cq-source">
                        <strong>{source['document_name']}</strong> | {source['chunk_reference']}
                        <div class="cq-small">Similarity: {float(source['similarity']):.3f}</div>
                        <p>{source['snippet']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.caption("No supporting chunk met the grounding threshold.")

    if payload.retrieved_chunks:
        with st.expander("Top retrieved chunks", expanded=False):
            for match in payload.retrieved_chunks:
                source = match.metadata.get("source", "Unknown document")
                chunk_index = match.metadata.get("chunk_index", "?")
                st.markdown(
                    f"**{source}** | Chunk {chunk_index} | Similarity `{match.similarity:.3f}`"
                )
                st.write(build_preview(match.text, limit=360))


def render_knowledge_base() -> None:
    st.title("Knowledge Base")
    st.caption("Inspect indexed documents, chunk counts, and extraction previews.")

    metric_cols = st.columns(3)
    metric_cols[0].metric("Documents", st.session_state.vector_store.document_count)
    metric_cols[1].metric("Chunks", st.session_state.vector_store.chunk_count)
    metric_cols[2].metric("Runtime", runtime_mode_short())
    metric_cols[2].caption(runtime_mode_label())

    if st.session_state.document_rows:
        st.dataframe(
            pd.DataFrame(st.session_state.document_rows),
            use_container_width=True,
            hide_index=True,
        )

        for document in st.session_state.documents:
            with st.expander(document.file_name, expanded=False):
                metadata = [
                    f"Type: {document.file_type}",
                    f"Characters: {len(document.text):,}",
                ]
                if document.page_count:
                    metadata.append(f"Pages: {document.page_count}")
                st.caption(" | ".join(metadata))
                st.text_area(
                    f"Extracted preview for {document.file_name}",
                    value=build_preview(document.text, limit=2400),
                    height=220,
                    disabled=True,
                )
    else:
        st.info("The knowledge base is empty. Upload a document from the Home page.")

    if st.button("Clear / reset knowledge base", type="secondary"):
        st.session_state.vector_store.reset()
        st.session_state.documents = []
        st.session_state.document_rows = []
        st.session_state.processed_signatures = set()
        st.session_state.messages = []
        st.session_state.summary_payload = None
        st.session_state.last_upload_report = []
        st.success("Knowledge base cleared.")
        st.rerun()


def render_project_guide() -> None:
    st.title("Project Guide")
    st.markdown(
        """
        CampusQuery AI is organized as a modular RAG application:

        1. `document_loader.py` extracts PDF, TXT, and DOCX text.
        2. `text_processor.py` cleans and chunks content with LangChain text splitting.
        3. `vector_store.py` embeds chunks with Sentence Transformers and searches them in ChromaDB.
        4. `chatbot.py` produces grounded answers with OpenAI when configured, or local extractive fallback otherwise.
        5. `summarizer.py` builds document summaries and structured highlights.
        """
    )
    st.markdown(
        """
        **Quick validation path**

        - Load the bundled sample FAQ.
        - Ask: `What is the admission process?`
        - Ask: `Are scholarships available?`
        - Ask: `What are the fees?`
        - Open the source expander to inspect the supporting chunk.
        """
    )


def build_chat_transcript() -> str:
    lines: list[str] = []
    for message in st.session_state.messages:
        role = str(message["role"]).capitalize()
        lines.append(f"{role}: {message['content']}")
        payload = message.get("payload")
        if isinstance(payload, AnswerPayload) and payload.sources:
            for source in payload.sources:
                lines.append(
                    f"  Source: {source['document_name']} | {source['chunk_reference']} | "
                    f"Similarity {float(source['similarity']):.3f}"
                )
        lines.append("")
    return "\n".join(lines).strip()


def main() -> None:
    apply_theme()
    initialize_state()
    page = render_sidebar()
    if page == "Home":
        render_home()
    elif page == "Knowledge Base":
        render_knowledge_base()
    else:
        render_project_guide()


if __name__ == "__main__":
    main()
