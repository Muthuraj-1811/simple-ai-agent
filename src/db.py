from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "app.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _get_connection() -> Iterator[sqlite3.Connection]:
    db_path = Path(DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _user_row_to_dict(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "username": row["username"],
        "created_at": row["created_at"],
    }


def _chat_row_to_dict(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "title": row["title"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _doc_row_to_dict(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "filename": row["filename"],
        "stored_path": row["stored_path"],
        "chunk_count": row["chunk_count"],
        "uploaded_at": row["uploaded_at"],
    }


def init_db() -> None:
    """Initialize SQLite tables for users, chats, and documents."""
    with _get_connection() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                uploaded_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS user_memory (
                user_id INTEGER PRIMARY KEY,
                summary TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chats_user_updated
                ON chats(user_id, updated_at DESC);

            CREATE INDEX IF NOT EXISTS idx_documents_user_uploaded
                ON documents(user_id, uploaded_at DESC);
            """
        )


def create_user(username: str, password: str) -> dict:
    """Create a new user with a hashed password."""
    clean_username = (username or "").strip()
    if not clean_username:
        raise ValueError("Username cannot be empty.")
    if not isinstance(password, str) or len(password) < 4:
        raise ValueError("Password must be at least 4 characters long.")

    password_hash = generate_password_hash(password)
    now = _utc_now()

    with _get_connection() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (clean_username, password_hash, now),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Username '{clean_username}' already exists.") from exc

        row = conn.execute(
            "SELECT id, username, created_at FROM users WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
        return _user_row_to_dict(row)


def authenticate_user(username: str, password: str) -> dict | None:
    """Verify username and password, returning user dict or None."""
    clean_username = (username or "").strip()
    if not clean_username or not isinstance(password, str) or not password:
        return None

    with _get_connection() as conn:
        row = conn.execute(
            "SELECT id, username, password_hash, created_at FROM users WHERE username = ?",
            (clean_username,),
        ).fetchone()
        if row is None or not check_password_hash(row["password_hash"], password):
            return None
        return _user_row_to_dict(row)


def get_user_by_id(user_id: int) -> dict | None:
    """Fetch a user by ID."""
    with _get_connection() as conn:
        row = conn.execute(
            "SELECT id, username, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return _user_row_to_dict(row) if row is not None else None


def list_chats(user_id: int) -> list[dict]:
    """List all chats owned by user_id, newest updated first."""
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, user_id, title, created_at, updated_at
            FROM chats
            WHERE user_id = ?
            ORDER BY updated_at DESC, id DESC
            """,
            (user_id,),
        ).fetchall()
        return [_chat_row_to_dict(row) for row in rows]


def create_chat(user_id: int, title: str = "New Chat") -> dict:
    """Create a new chat owned by user_id."""
    clean_title = (title or "").strip() or "New Chat"
    now = _utc_now()
    with _get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO chats (user_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, clean_title, now, now),
        )
        row = conn.execute(
            "SELECT id, user_id, title, created_at, updated_at FROM chats WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
        return _chat_row_to_dict(row)


def get_chat(user_id: int, chat_id: int) -> dict | None:
    """Fetch a single chat owned by user_id."""
    with _get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, user_id, title, created_at, updated_at
            FROM chats
            WHERE id = ? AND user_id = ?
            """,
            (chat_id, user_id),
        ).fetchone()
        return _chat_row_to_dict(row) if row is not None else None


def rename_chat(user_id: int, chat_id: int, title: str) -> dict | None:
    """Rename a chat owned by user_id."""
    clean_title = (title or "").strip()
    if not clean_title:
        raise ValueError("Chat title cannot be empty.")
    now = _utc_now()
    with _get_connection() as conn:
        cur = conn.execute(
            """
            UPDATE chats
            SET title = ?, updated_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (clean_title, now, chat_id, user_id),
        )
        if cur.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT id, user_id, title, created_at, updated_at FROM chats WHERE id = ? AND user_id = ?",
            (chat_id, user_id),
        ).fetchone()
        return _chat_row_to_dict(row) if row is not None else None


def touch_chat(user_id: int, chat_id: int, title: str | None = None) -> None:
    """Update chat updated_at timestamp and optionally its title."""
    now = _utc_now()
    clean_title = title.strip() if isinstance(title, str) and title.strip() else None
    with _get_connection() as conn:
        if clean_title is not None:
            conn.execute(
                """
                UPDATE chats
                SET title = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (clean_title, now, chat_id, user_id),
            )
        else:
            conn.execute(
                """
                UPDATE chats
                SET updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (now, chat_id, user_id),
            )


def delete_chat(user_id: int, chat_id: int) -> bool:
    """Delete a chat owned by user_id."""
    with _get_connection() as conn:
        cur = conn.execute(
            "DELETE FROM chats WHERE id = ? AND user_id = ?",
            (chat_id, user_id),
        )
        return cur.rowcount > 0


def list_documents(user_id: int) -> list[dict]:
    """List all documents owned by user_id, newest uploaded first."""
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, user_id, filename, stored_path, chunk_count, uploaded_at
            FROM documents
            WHERE user_id = ?
            ORDER BY uploaded_at DESC, id DESC
            """,
            (user_id,),
        ).fetchall()
        return [_doc_row_to_dict(row) for row in rows]


def add_document_record(
    user_id: int,
    filename: str,
    stored_path: str,
    chunk_count: int,
) -> dict:
    """Insert a document metadata record for user_id."""
    now = _utc_now()
    with _get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO documents (user_id, filename, stored_path, chunk_count, uploaded_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, filename, stored_path, int(chunk_count), now),
        )
        row = conn.execute(
            """
            SELECT id, user_id, filename, stored_path, chunk_count, uploaded_at
            FROM documents
            WHERE id = ?
            """,
            (cur.lastrowid,),
        ).fetchone()
        return _doc_row_to_dict(row)


def delete_document_record(user_id: int, doc_id: int) -> dict | None:
    """Delete a document record owned by user_id and return the deleted record."""
    with _get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, user_id, filename, stored_path, chunk_count, uploaded_at
            FROM documents
            WHERE id = ? AND user_id = ?
            """,
            (doc_id, user_id),
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "DELETE FROM documents WHERE id = ? AND user_id = ?",
            (doc_id, user_id),
        )
        return _doc_row_to_dict(row)


def get_user_memory(user_id: int) -> str:
    """Return the shared cross-chat summary memory for user_id."""
    with _get_connection() as conn:
        row = conn.execute(
            "SELECT summary FROM user_memory WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        return row["summary"] if row is not None and row["summary"] else ""


def save_user_memory(user_id: int, summary: str) -> None:
    """Upsert the shared cross-chat summary memory for user_id."""
    now = _utc_now()
    clean_summary = (summary or "").strip()
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO user_memory (user_id, summary, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                summary = excluded.summary,
                updated_at = excluded.updated_at
            """,
            (user_id, clean_summary, now),
        )
