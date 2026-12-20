from __future__ import annotations

import shutil
import threading
import uuid
from pathlib import Path
from typing import BinaryIO

from langchain_community.vectorstores import FAISS
from werkzeug.utils import secure_filename

from src import db
from src.helper import ALLOWED_EXTENSIONS, chunk_documents, get_embedding, load_document

BASE_DIR = Path(__file__).resolve().parent.parent
USERS_DATA_DIR = BASE_DIR / "data" / "users"

_user_locks_guard = threading.Lock()
_user_locks: dict[int, threading.Lock] = {}


def _get_user_lock(user_id: int) -> threading.Lock:
    with _user_locks_guard:
        lock = _user_locks.get(user_id)
        if lock is None:
            lock = threading.Lock()
            _user_locks[user_id] = lock
        return lock


def _user_uploads_dir(user_id: int) -> Path:
    return USERS_DATA_DIR / str(user_id) / "uploads"


def _user_index_dir(user_id: int) -> Path:
    return USERS_DATA_DIR / str(user_id) / "faiss_index"


def _index_exists(index_dir: Path) -> bool:
    return (index_dir / "index.faiss").exists() and (index_dir / "index.pkl").exists()


def _save_input_file(file_storage_or_path: str | Path | BinaryIO, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(file_storage_or_path, (str, Path)):
        shutil.copyfile(str(file_storage_or_path), str(dest_path))
        return
    if hasattr(file_storage_or_path, "save"):
        file_storage_or_path.save(str(dest_path))
        return
    if hasattr(file_storage_or_path, "read"):
        if hasattr(file_storage_or_path, "seek"):
            try:
                file_storage_or_path.seek(0)
            except OSError:
                pass
        data = file_storage_or_path.read()
        if isinstance(data, str):
            data = data.encode("utf-8")
        dest_path.write_bytes(data)
        return
    raise TypeError("Unsupported file input; expected path, FileStorage, or binary stream.")


def _rebuild_user_index_unlocked(user_id: int) -> None:
    index_dir = _user_index_dir(user_id)
    records = db.list_documents(user_id)

    all_chunks = []
    for rec in records:
        stored_path = Path(rec["stored_path"])
        if not stored_path.exists():
            continue
        docs = load_document(stored_path, original_filename=rec["filename"])
        chunks = chunk_documents(
            docs,
            original_filename=rec["filename"],
            doc_id=rec["id"],
        )
        all_chunks.extend(chunks)

    if not all_chunks:
        if index_dir.exists():
            shutil.rmtree(index_dir, ignore_errors=True)
        return

    embeddings = get_embedding()
    vectorstore = FAISS.from_documents(documents=all_chunks, embedding=embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))


def index_user_file(
    user_id: int,
    file_storage_or_path: str | Path | BinaryIO,
    filename: str,
) -> dict:
    """Save an uploaded file, chunk it, index into user's private FAISS, and record in SQLite."""
    display_name = Path(filename or "").name.strip()
    if not display_name:
        raise ValueError("Filename cannot be empty.")

    ext = Path(display_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    safe_name = secure_filename(display_name) or f"upload{ext}"
    if not safe_name.lower().endswith(ext):
        safe_name = f"{safe_name}{ext}"

    uploads_dir = _user_uploads_dir(user_id)
    stored_path = uploads_dir / f"{uuid.uuid4().hex}_{safe_name}"

    try:
        _save_input_file(file_storage_or_path, stored_path)
        docs = load_document(stored_path, original_filename=display_name)
        chunks = chunk_documents(docs, original_filename=display_name, doc_id=None)
        if not chunks:
            raise ValueError(f"Document '{display_name}' contains no extractable text.")
    except Exception:
        stored_path.unlink(missing_ok=True)
        raise

    lock = _get_user_lock(user_id)
    with lock:
        record = db.add_document_record(
            user_id=user_id,
            filename=display_name,
            stored_path=str(stored_path),
            chunk_count=len(chunks),
        )
        doc_id = record["id"]
        for chunk in chunks:
            chunk.metadata["doc_id"] = doc_id

        try:
            index_dir = _user_index_dir(user_id)
            embeddings = get_embedding()
            if _index_exists(index_dir):
                vectorstore = FAISS.load_local(
                    str(index_dir),
                    embeddings,
                    allow_dangerous_deserialization=True,
                )
                vectorstore.add_documents(chunks)
            else:
                vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)
            index_dir.mkdir(parents=True, exist_ok=True)
            vectorstore.save_local(str(index_dir))
        except Exception:
            db.delete_document_record(user_id, doc_id)
            stored_path.unlink(missing_ok=True)
            raise

    return record


def delete_user_document(user_id: int, doc_id: int) -> bool:
    """Delete a user's document from DB and disk, then rebuild their FAISS index."""
    lock = _get_user_lock(user_id)
    with lock:
        deleted = db.delete_document_record(user_id, doc_id)
        if deleted is None:
            return False
        Path(deleted["stored_path"]).unlink(missing_ok=True)
        _rebuild_user_index_unlocked(user_id)
        return True


def search_user_docs(user_id: int, query: str, k: int = 4) -> list[dict]:
    """Search a user's private FAISS index, returning [{content, filename, page}]."""
    clean_query = (query or "").strip()
    if not clean_query or k <= 0:
        return []

    lock = _get_user_lock(user_id)
    with lock:
        index_dir = _user_index_dir(user_id)
        if not _index_exists(index_dir):
            return []
        embeddings = get_embedding()
        vectorstore = FAISS.load_local(
            str(index_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        results = vectorstore.similarity_search(clean_query, k=k)

    return [
        {
            "content": doc.page_content,
            "filename": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page"),
        }
        for doc in results
    ]
