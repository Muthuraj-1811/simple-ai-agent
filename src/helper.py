from __future__ import annotations

import threading
import zipfile
from pathlib import Path

from docx import Document as DocxDocument
from docx.opc.exceptions import PackageNotFoundError
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf.errors import FileNotDecryptedError, PdfReadError, PyPdfError

ALLOWED_EXTENSIONS: set[str] = {".pdf", ".txt", ".md", ".docx"}
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_embedding_lock = threading.Lock()
_embedding_instance: HuggingFaceEmbeddings | None = None


def get_embedding() -> HuggingFaceEmbeddings:
    """Return a cached singleton HuggingFaceEmbeddings instance."""
    global _embedding_instance
    if _embedding_instance is None:
        with _embedding_lock:
            if _embedding_instance is None:
                try:
                    _embedding_instance = HuggingFaceEmbeddings(
                        model_name=EMBEDDING_MODEL_NAME,
                        model_kwargs={"local_files_only": True},
                    )
                except Exception:
                    _embedding_instance = HuggingFaceEmbeddings(
                        model_name=EMBEDDING_MODEL_NAME
                    )
    return _embedding_instance


def _extract_docx_table_lines(tables: object, seen_tcs: set[int]) -> list[str]:
    """Extract readable row lines from python-docx tables, deduplicating merged cells."""
    lines: list[str] = []
    for table in tables:  # type: ignore[attr-defined]
        for row in table.rows:
            row_cells: list[str] = []
            for cell in row.cells:
                tc_id = id(cell._tc)
                if tc_id in seen_tcs:
                    continue
                seen_tcs.add(tc_id)
                cell_parts = [
                    p.text.strip()
                    for p in cell.paragraphs
                    if p.text and p.text.strip()
                ]
                cell_text = " ".join(cell_parts).strip()
                if cell_text:
                    row_cells.append(cell_text)
                if cell.tables:
                    row_cells.extend(_extract_docx_table_lines(cell.tables, seen_tcs))
            if row_cells:
                lines.append(" | ".join(row_cells))
    return lines


def load_document(
    file_path: str | Path,
    original_filename: str | None = None,
) -> list[Document]:
    """Load a .pdf, .txt, .md, or .docx file into LangChain Document objects."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
        )

    source_name = original_filename or path.name

    try:
        if not path.is_file():
            raise ValueError(f"Could not read file '{source_name}'.")
    except OSError as exc:
        raise ValueError(f"Could not read file '{source_name}'.") from exc

    if ext == ".pdf":
        try:
            docs = PyPDFLoader(str(path)).load()
        except FileNotDecryptedError as exc:
            raise ValueError(
                f"PDF file '{source_name}' is encrypted and cannot be read."
            ) from exc
        except (PdfReadError, PyPdfError, ValueError, OSError, Exception) as exc:
            raise ValueError(
                f"PDF file '{source_name}' is corrupt or unreadable."
            ) from exc

        for doc in docs:
            raw_page = doc.metadata.get("page")
            if isinstance(raw_page, int) and not isinstance(raw_page, bool):
                doc.metadata["page"] = raw_page + 1
            else:
                doc.metadata["page"] = None
    elif ext in {".txt", ".md"}:
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"Could not read file '{source_name}'.") from exc

        if b"\x00" in raw_bytes:
            raise ValueError(
                f"Text file '{source_name}' appears to be binary or unreadable."
            )

        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = raw_bytes.decode("cp1252")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"Text file '{source_name}' could not be decoded as UTF-8 or Windows-1252."
                ) from exc

        text = text.lstrip("\ufeff")
        docs = (
            [Document(page_content=text, metadata={"source": source_name, "page": None})]
            if text.strip()
            else []
        )
    elif ext == ".docx":
        try:
            docx_file = DocxDocument(str(path))
            parts = [
                p.text.strip()
                for p in docx_file.paragraphs
                if p.text and p.text.strip()
            ]
            parts.extend(_extract_docx_table_lines(docx_file.tables, set()))
            text = "\n".join(parts)
        except (
            PackageNotFoundError,
            zipfile.BadZipFile,
            KeyError,
            ValueError,
            OSError,
            Exception,
        ) as exc:
            raise ValueError(
                f"DOCX file '{source_name}' is corrupt or unreadable."
            ) from exc

        docs = (
            [Document(page_content=text, metadata={"source": source_name, "page": None})]
            if text
            else []
        )
    else:
        docs = []

    for doc in docs:
        doc.metadata["source"] = source_name
        if "page" not in doc.metadata:
            doc.metadata["page"] = None

    return docs


def chunk_documents(
    docs: list[Document],
    original_filename: str,
    doc_id: int | None = None,
) -> list[Document]:
    """Split documents into 500-char chunks with 50-char overlap and clean metadata."""
    if not docs:
        return []

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    raw_chunks = splitter.split_documents(docs)
    chunks: list[Document] = []
    for chunk in raw_chunks:
        if not chunk.page_content or not chunk.page_content.strip():
            continue
        raw_page = chunk.metadata.get("page")
        page_num = (
            int(raw_page)
            if isinstance(raw_page, int) and not isinstance(raw_page, bool)
            else None
        )
        chunk.metadata = {
            "source": original_filename,
            "doc_id": doc_id,
            "page": page_num,
        }
        chunks.append(chunk)
    return chunks
