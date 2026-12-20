from __future__ import annotations

import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, wrap_model_call
from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
    trim_messages,
)
from langgraph.checkpoint.sqlite import SqliteSaver

from src import db
from src.tools import build_tools_for_user

load_dotenv()

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_CHECKPOINTS_DB_PATH = _DATA_DIR / "checkpoints.db"
_MAX_LLM_HISTORY_MESSAGES = 16
_MAX_COMMON_MEMORY_CHARS = 2000
_DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_SOURCE_PATTERN = re.compile(r"\[Source:\s*([^\]]+?)(?:,\s*p\.(\d+))?\]")

SYSTEM_PROMPT = (
    "You are a helpful, accurate AI assistant with access to the user's private "
    "knowledge base and free external tools.\n"
    "- When asked about uploaded files or notes, call `search_documents` first and "
    "cite filename and page number (e.g. `(filename.pdf, p.3)` or `(notes.md)`).\n"
    "- Use `web_search` for current info, `wikipedia_lookup` for background facts, "
    "`get_weather` for city weather, `calculator` for math, and `read_webpage` for URLs.\n"
    "- Be concise, clear, and honest if something cannot be found or verified."
)

_init_lock = threading.Lock()
_memory_locks_guard = threading.Lock()
_memory_locks: dict[int, threading.Lock] = {}
_llm_instance: Any = None
_checkpointer_instance: SqliteSaver | None = None


def get_active_model_name() -> str:
    load_dotenv()
    return os.getenv("GEMINI_MODEL", _DEFAULT_GEMINI_MODEL).strip() or _DEFAULT_GEMINI_MODEL


def format_model_display_name(model_name: str | None = None) -> str:
    raw = (model_name or get_active_model_name()).strip().removeprefix("models/")
    match = re.match(r"^gemini-([0-9.]+)-(.+)$", raw, re.IGNORECASE)
    if not match:
        return raw.replace("-", " ").title()
    parts = [p.capitalize() for p in match.group(2).split("-") if p]
    return f"Gemini {match.group(1)} {'-'.join(parts)}".strip()


def _get_llm() -> Any:
    global _llm_instance
    if _llm_instance is None:
        with _init_lock:
            if _llm_instance is None:
                _llm_instance = init_chat_model(
                    model=get_active_model_name(),
                    model_provider="google_genai",
                    timeout=30.0,
                    max_retries=2,
                )
    return _llm_instance


def _get_checkpointer() -> SqliteSaver:
    global _checkpointer_instance
    if _checkpointer_instance is None:
        with _init_lock:
            if _checkpointer_instance is None:
                _DATA_DIR.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(
                    os.fspath(_CHECKPOINTS_DB_PATH),
                    check_same_thread=False,
                    timeout=30.0,
                )
                conn.execute("PRAGMA journal_mode = WAL")
                saver = SqliteSaver(conn)
                saver.setup()
                _checkpointer_instance = saver
    return _checkpointer_instance


def _thread_id(user_id: int, chat_id: int) -> str:
    return f"user-{user_id}:chat-{chat_id}"


def _get_memory_lock(user_id: int) -> threading.Lock:
    with _memory_locks_guard:
        return _memory_locks.setdefault(user_id, threading.Lock())


def _add_unique(target: list[str], seen: set[str], value: str) -> bool:
    if value and value not in seen:
        seen.add(value)
        target.append(value)
        return True
    return False


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b if isinstance(b, str) else b.get("text", "")
            for b in content
            if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text")
        )
    return ""


def _extract_sources(tool_output: str) -> list[str]:
    sources: list[str] = []
    seen: set[str] = set()
    for match in _SOURCE_PATTERN.finditer(tool_output):
        filename = match.group(1).strip()
        page = match.group(2)
        label = f"{filename} (p.{page.strip()})" if page else filename
        _add_unique(sources, seen, label)
    return sources


def _build_system_prompt(user_id: int) -> str:
    common_memory = db.get_user_memory(user_id).strip()
    if not common_memory:
        return SYSTEM_PROMPT
    return (
        f"{SYSTEM_PROMPT}\n\n"
        "Common Memory (important facts, preferences, and questions summarized from "
        "this user's previous chats — use it whenever relevant, even in a new chat):\n"
        f"{common_memory}"
    )


def _update_common_memory(user_id: int, user_message: str, assistant_reply: str) -> None:
    if not user_message.strip() or not assistant_reply.strip():
        return
    try:
        with _get_memory_lock(user_id):
            existing = db.get_user_memory(user_id).strip()
            prompt = (
                "Maintain a compact shared memory across all chats for one user.\n"
                "Keep ONLY important facts/preferences, key questions asked, answers, "
                "and project details worth recalling in future chats. Skip small talk.\n"
                f"Merge duplicates as concise plain-text bullets under {_MAX_COMMON_MEMORY_CHARS} chars.\n"
                "If nothing new matters, reply with exactly: NO_CHANGE\n\n"
                f"Existing memory:\n{existing or '(empty)'}\n\n"
                f"Latest exchange:\nUser: {user_message[:1500]}\nAssistant: {assistant_reply[:1500]}\n\n"
                "Updated memory:"
            )
            response = _get_llm().invoke([HumanMessage(content=prompt)])
            updated = _extract_text(getattr(response, "content", "")).strip()
            if updated and updated.upper() != "NO_CHANGE":
                db.save_user_memory(user_id, updated[:_MAX_COMMON_MEMORY_CHARS].rstrip())
    except Exception:
        pass


def _schedule_common_memory_update(user_id: int, user_message: str, assistant_reply: str) -> None:
    threading.Thread(
        target=_update_common_memory,
        args=(user_id, user_message, assistant_reply),
        daemon=True,
    ).start()


def _trim_conversation_window(messages: list[AnyMessage]) -> list[AnyMessage]:
    if len(messages) <= _MAX_LLM_HISTORY_MESSAGES:
        return messages
    trimmed = trim_messages(
        messages,
        max_tokens=_MAX_LLM_HISTORY_MESSAGES,
        token_counter=len,
        strategy="last",
        start_on="human",
        end_on=("human", "tool", "ai"),
        allow_partial=False,
    )
    if trimmed:
        return trimmed
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            return list(messages[idx:])
    return list(messages[-_MAX_LLM_HISTORY_MESSAGES:])


@wrap_model_call
def _window_trim_middleware(request: ModelRequest, handler: Any) -> Any:
    msgs = list(request.messages)
    trimmed = _trim_conversation_window(msgs)
    return handler(request.override(messages=trimmed) if trimmed != msgs else request)


def _build_agent(user_id: int) -> Any:
    return create_agent(
        model=_get_llm(),
        tools=build_tools_for_user(user_id),
        system_prompt=_build_system_prompt(user_id),
        middleware=[_window_trim_middleware],
        checkpointer=_get_checkpointer(),
    )


def _checkpoint_messages(agent: Any, config: dict[str, Any]) -> list[AnyMessage] | None:
    try:
        tup = getattr(agent, "checkpointer", None).get_tuple(config)
        msgs = ((tup.checkpoint.get("channel_values") or {}).get("messages") or []) if tup else []
        return msgs if isinstance(msgs, list) else None
    except Exception:
        return None


def _rollback_incomplete_turn(agent: Any, config: dict[str, Any], prev_ids: set[str] | None) -> None:
    if prev_ids is None or agent is None:
        return
    msgs = _checkpoint_messages(agent, config) or []
    removals = [RemoveMessage(id=m.id) for m in msgs if getattr(m, "id", None) and m.id not in prev_ids]
    if removals:
        try:
            agent.update_state(config, {"messages": removals})
        except Exception:
            pass


def stream_agent(user_id: int, chat_id: int, message: str) -> Iterator[dict[str, Any]]:
    """Run one user turn and yield SSE-ready event dicts."""
    clean_message = (message or "").strip()
    if not clean_message:
        yield {"type": "error", "message": "Message cannot be empty."}
        return

    config = {"configurable": {"thread_id": _thread_id(user_id, chat_id)}}
    reply_parts: list[str] = []
    update_texts: list[str] = []
    tools_used: list[str] = []
    sources: list[str] = []
    seen_tools: set[str] = set()
    seen_call_ids: set[str] = set()
    seen_sources: set[str] = set()
    needs_sep = False
    completed = False
    agent: Any = None
    prev_ids: set[str] | None = None

    try:
        agent = _build_agent(user_id)
        existing = _checkpoint_messages(agent, config)
        prev_ids = {m.id for m in existing if getattr(m, "id", None)} if existing is not None else None

        for mode, payload in agent.stream(
            {"messages": [{"role": "user", "content": clean_message}]},
            config=config,
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                msg, meta = payload
                if meta.get("langgraph_node") == "model" and isinstance(msg, (AIMessage, AIMessageChunk)):
                    for tc in getattr(msg, "tool_calls", None) or []:
                        name = tc.get("name")
                        tc_id = tc.get("id") or f"{name}:{len(seen_call_ids)}"
                        if name and tc_id not in seen_call_ids:
                            seen_call_ids.add(tc_id)
                            _add_unique(tools_used, seen_tools, name)
                            yield {"type": "tool", "name": name}
                    text = _extract_text(msg.content)
                    if text:
                        if needs_sep and reply_parts and not reply_parts[-1].endswith("\n\n") and not text.startswith("\n\n"):
                            sep = "\n" if reply_parts[-1].endswith("\n") else "\n\n"
                            reply_parts.append(sep)
                            yield {"type": "token", "text": sep}
                        needs_sep = False
                        reply_parts.append(text)
                        yield {"type": "token", "text": text}
                elif isinstance(msg, ToolMessage):
                    needs_sep = bool(reply_parts)
                    if getattr(msg, "name", None) == "search_documents":
                        for src in _extract_sources(_extract_text(msg.content)):
                            _add_unique(sources, seen_sources, src)

            elif mode == "updates" and isinstance(payload, dict):
                for msg in (payload.get("model") or {}).get("messages") or []:
                    if isinstance(msg, AIMessage):
                        text = _extract_text(msg.content).strip()
                        if text:
                            update_texts.append(text)
                for msg in (payload.get("tools") or {}).get("messages") or []:
                    if isinstance(msg, ToolMessage) and getattr(msg, "name", None) == "search_documents":
                        for src in _extract_sources(_extract_text(msg.content)):
                            _add_unique(sources, seen_sources, src)
                if reply_parts:
                    needs_sep = True

        full_reply = "".join(reply_parts).strip()
        if not full_reply and update_texts:
            full_reply = "\n\n".join(update_texts).strip()
            yield {"type": "token", "text": full_reply}

        completed = True
        if full_reply:
            _schedule_common_memory_update(user_id, clean_message, full_reply)
        yield {"type": "done", "reply": full_reply, "tools_used": tools_used, "sources": sources}
    except Exception as exc:
        _rollback_incomplete_turn(agent, config, prev_ids)
        completed = True
        msg = str(exc)
        if isinstance(exc, TimeoutError) or any(k in msg.lower() for k in ("timeout", "timed out", "deadline_exceeded", "504")):
            yield {"type": "error", "message": "The AI model timed out while responding. Please try again."}
        else:
            yield {"type": "error", "message": msg or "Agent execution failed."}
    finally:
        if not completed:
            _rollback_incomplete_turn(agent, config, prev_ids)


def get_thread_messages(user_id: int, chat_id: int) -> list[dict[str, Any]]:
    """Read persisted human and assistant turns (including tools_used and sources)."""
    config = {"configurable": {"thread_id": _thread_id(user_id, chat_id)}}
    tup = _get_checkpointer().get_tuple(config)
    if tup is None:
        return []

    raw_messages = (tup.checkpoint.get("channel_values") or {}).get("messages") or []
    history: list[dict[str, Any]] = []
    texts: list[str] = []
    tools: list[str] = []
    sources: list[str] = []
    seen_tools: set[str] = set()
    seen_sources: set[str] = set()

    def _flush() -> None:
        if texts:
            history.append({
                "role": "assistant",
                "content": "\n\n".join(texts),
                "tools_used": list(tools),
                "sources": list(sources),
            })
        texts.clear()
        tools.clear()
        sources.clear()
        seen_tools.clear()
        seen_sources.clear()

    for msg in raw_messages:
        if isinstance(msg, HumanMessage):
            _flush()
            text = _extract_text(msg.content).strip()
            if text:
                history.append({"role": "user", "content": text})
        elif isinstance(msg, AIMessage):
            for tc in getattr(msg, "tool_calls", None) or []:
                _add_unique(tools, seen_tools, tc.get("name", ""))
            text = _extract_text(msg.content).strip()
            if text:
                texts.append(text)
        elif isinstance(msg, ToolMessage):
            tool_name = getattr(msg, "name", None) or ""
            _add_unique(tools, seen_tools, tool_name)
            if tool_name == "search_documents":
                for src in _extract_sources(_extract_text(msg.content)):
                    _add_unique(sources, seen_sources, src)

    _flush()
    return history


def delete_thread_history(user_id: int, chat_id: int) -> None:
    _get_checkpointer().delete_thread(_thread_id(user_id, chat_id))
