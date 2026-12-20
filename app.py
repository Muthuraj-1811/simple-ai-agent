from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterator

import gradio as gr
from dotenv import load_dotenv

try:
    import spaces
except ImportError:
    spaces = None


def _register_gpu(fn):
    return spaces.GPU(fn) if spaces is not None else fn


@_register_gpu
def _zerogpu_ready() -> str:
    """Register a ZeroGPU handler so Hugging Face free Gradio Spaces boot cleanly."""
    return "ready"

from src.agent import (
    delete_thread_history,
    format_model_display_name,
    get_active_model_name,
    get_thread_messages,
    stream_agent,
)
from src.db import (
    authenticate_user,
    create_chat,
    create_user,
    delete_chat,
    get_chat,
    get_user_memory,
    init_db,
    list_chats,
    list_documents,
    touch_chat,
)
from src.store import ALLOWED_EXTENSIONS, delete_user_document, index_user_file

load_dotenv()
init_db()

MODEL_LABEL = format_model_display_name(get_active_model_name())
TOOL_LABELS = {
    "search_documents": "Docs",
    "web_search": "Web",
    "wikipedia_lookup": "Wiki",
    "get_weather": "Weather",
    "calculator": "Calc",
    "read_webpage": "Reader",
}

CUSTOM_CSS = """
:root {
  color-scheme: light;
  --bg: #faf8f5;
  --surface: #ffffff;
  --surface-soft: #f3efe9;
  --border: #e6e1d8;
  --text: #292524;
  --muted: #6b635b;
  --accent: #c2623a;
  --accent-hover: #a8522f;
  --pill-bg: #f6ebe5;
  --pill-border: #ead2c6;
  --pill-text: #9a4a2a;
  --user-bg: #ece7df;
  --user-text: #292524;
  --code-bg: #efeae2;
}

html.style-b-dark {
  color-scheme: dark;
  --bg: #1a1816;
  --surface: #24211e;
  --surface-soft: #2e2925;
  --border: #3a342e;
  --text: #f5f0e8;
  --muted: #b5aba0;
  --accent: #d97757;
  --accent-hover: #c56748;
  --pill-bg: rgba(217, 119, 87, 0.14);
  --pill-border: rgba(217, 119, 87, 0.32);
  --pill-text: #f0a489;
  --user-bg: #322d28;
  --user-text: #f5f0e8;
  --code-bg: #1b1815;
}

/* Uniform background across full viewport (no black gutters) */
html,
body,
gradio-app,
.gradio-container,
.main,
.contain {
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: "Inter", system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
  max-width: 1340px !important;
  margin: 0 auto !important;
  padding: 16px 20px 24px !important;
}

/* Clean single-border cards */
.auth-wrap {
  max-width: 440px !important;
  margin: 56px auto !important;
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  padding: 28px !important;
}

.bento-header {
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  flex-wrap: nowrap !important;
  gap: 14px !important;
  padding: 12px 18px !important;
  margin-bottom: 14px !important;
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
}

.bento-header > * {
  border: none !important;
  background: transparent !important;
  padding: 0 !important;
  box-shadow: none !important;
}

.header-actions {
  display: flex !important;
  align-items: center !important;
  justify-content: flex-end !important;
  gap: 10px !important;
  flex-grow: 0 !important;
  flex-shrink: 0 !important;
  width: auto !important;
  min-width: fit-content !important;
}

.header-actions button {
  width: auto !important;
  min-width: unset !important;
  flex: 0 0 auto !important;
  padding: 6px 14px !important;
  white-space: nowrap !important;
}

.bento-card {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 14px !important;
  gap: 10px !important;
}

/* Remove nested Gradio box borders inside cards */
.bento-card .block,
.bento-card .form,
.bento-card .gr-box,
.bento-card .container,
.bento-card .label-wrap,
.bento-chat .block,
.bento-chat .form,
.bento-chat .wrapper,
.bento-chat .bubble-wrap,
.composer-row .block,
.composer-row .form {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}

.bento-card .accordion {
  background: var(--surface-soft) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  padding: 6px 10px !important;
}

.brand-row {
  display: flex;
  flex-direction: column;
  gap: 2px;
  white-space: nowrap;
}

.brand-title {
  margin: 0;
  font-size: 17px;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--text);
}

.brand-sub {
  margin: 0;
  font-size: 12px;
  color: var(--muted);
  white-space: nowrap;
}

.user-chip {
  font-size: 12.5px;
  color: var(--muted);
  white-space: nowrap;
  padding: 0 4px;
}

.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container h4,
.gradio-container p,
.gradio-container li,
.gradio-container span,
.gradio-container strong,
.gradio-container em,
.gradio-container label,
.gradio-container td,
.gradio-container th,
.gradio-container blockquote,
.gradio-container .prose,
.gradio-container .prose *,
.gradio-container .md,
.gradio-container .md *,
.bento-chat .message,
.bento-chat .message *,
.bento-card .label-wrap,
.bento-card .accordion button,
.bento-card .accordion button span {
  color: var(--text) !important;
}

.gradio-container a {
  color: var(--accent) !important;
}

.gradio-container code,
.gradio-container pre {
  background: var(--code-bg) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 6px !important;
}

.gradio-container code {
  padding: 1px 5px !important;
}

.gradio-container pre {
  padding: 10px 12px !important;
}

.gradio-container .brand-sub,
.gradio-container .user-chip,
.gradio-container .block > label > span,
.gradio-container .label-wrap span {
  color: var(--muted) !important;
}

.gradio-container .brand-sub {
  font-size: 12px !important;
}

.gradio-container .block > label > span,
.gradio-container .label-wrap span {
  font-size: 12px !important;
  font-weight: 500 !important;
}

/* Keep primary button text white & tool pills accented in both modes */
.gradio-container button.primary,
.gradio-container button.primary * {
  color: #ffffff !important;
}

.gradio-container .tool-pill {
  color: var(--pill-text) !important;
}

/* Fix Gradio dark label chips ("Conversation", "Upload ...") */
.gradio-container [data-testid="block-label"],
.gradio-container .block > label {
  background: var(--surface-soft) !important;
  border: 1px solid var(--border) !important;
  border-radius: 7px !important;
  color: var(--muted) !important;
}

.gradio-container [data-testid="block-label"] *,
.gradio-container .block > label * {
  color: var(--muted) !important;
}

/* Fix Chatbot action/copy icon buttons in both modes */
.gradio-container .icon-button,
.gradio-container .icon-button-wrapper button,
.gradio-container .message-buttons button,
.gradio-container [data-testid="chatbot"] button.copy-code-button,
.gradio-container [data-testid="chatbot"] .icon-button-wrapper {
  background: var(--surface-soft) !important;
  border: 1px solid var(--border) !important;
  color: var(--muted) !important;
  border-radius: 7px !important;
}

.gradio-container .icon-button svg,
.gradio-container .icon-button-wrapper svg,
.gradio-container .message-buttons svg {
  color: var(--muted) !important;
  stroke: var(--muted) !important;
}

/* Fix upload dropzone text & icon contrast */
.kb-upload .empty,
.kb-upload .empty *,
.kb-upload .or,
.kb-upload span,
.kb-upload svg {
  color: var(--muted) !important;
  stroke: var(--muted) !important;
}

/* Fix dropdown outer/inner borders */
.bento-card .wrap,
.bento-card .secondary-wrap,
.bento-card [data-testid="dropdown"] input {
  border-color: var(--border) !important;
  background: var(--surface-soft) !important;
  color: var(--text) !important;
  box-shadow: none !important;
}

/* Dropdown menu options & placeholders */
.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
  color: var(--muted) !important;
  opacity: 0.9 !important;
}

.gradio-container ul[role="listbox"],
.gradio-container .options {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  color: var(--text) !important;
}

.gradio-container ul[role="listbox"] li,
.gradio-container .options .item {
  color: var(--text) !important;
  background: transparent !important;
}

.gradio-container ul[role="listbox"] li:hover,
.gradio-container .options .item:hover,
.gradio-container ul[role="listbox"] li.selected,
.gradio-container .options .item.selected {
  background: var(--surface-soft) !important;
  color: var(--text) !important;
}

/* Tabs (Sign In / Create Account) */
.gradio-container .tab-nav button {
  color: var(--muted) !important;
  background: transparent !important;
}

.gradio-container .tab-nav button.selected {
  color: var(--text) !important;
  border-bottom-color: var(--accent) !important;
}

/* Inputs & dropdowns: one crisp border */
.gradio-container input,
.gradio-container textarea,
.gradio-container select {
  background: var(--surface-soft) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 9px !important;
  font-size: 13px !important;
}

.bento-card .wrap-inner {
  background: var(--surface-soft) !important;
  border: 1px solid var(--border) !important;
  border-radius: 9px !important;
  padding: 2px 6px !important;
}

/* Compact file dropzone */
.kb-upload .upload-container,
.kb-upload [data-testid="file-upload"],
.kb-upload .empty {
  min-height: 92px !important;
  height: auto !important;
  padding: 12px 10px !important;
  border: 1.5px dashed var(--border) !important;
  border-radius: 10px !important;
  background: var(--surface) !important;
}

/* Buttons */
.gradio-container button.primary {
  background: var(--accent) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 9px !important;
  font-weight: 500 !important;
  box-shadow: none !important;
}

.gradio-container button.primary:hover {
  background: var(--accent-hover) !important;
}

.gradio-container button.secondary {
  background: var(--surface-soft) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 9px !important;
  box-shadow: none !important;
}

/* Chat messages */
.bento-chat .message.user {
  background: var(--user-bg) !important;
  color: var(--user-text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px 14px 4px 14px !important;
  box-shadow: none !important;
}

.bento-chat .message.user * {
  color: var(--user-text) !important;
}

.bento-chat .message.bot {
  background: var(--surface-soft) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px 14px 14px 4px !important;
  box-shadow: none !important;
}

/* Tool pills */
.tool-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}

.tool-pill {
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 500;
  background: var(--pill-bg);
  color: var(--pill-text);
  border: 1px solid var(--pill-border);
}

.theme-btn {
  border-radius: 999px !important;
  font-size: 12px !important;
}

/* Composer */
.composer-row {
  margin-top: 8px !important;
  padding: 6px 8px !important;
  border-radius: 12px !important;
  background: var(--surface-soft) !important;
  border: 1px solid var(--border) !important;
  align-items: center !important;
  gap: 8px !important;
}

.composer-row textarea {
  border: none !important;
  background: transparent !important;
}
"""

THEME_TOGGLE_JS = """
() => {
  const isDark = document.documentElement.classList.toggle("style-b-dark");
  try { localStorage.setItem("style-b-theme", isDark ? "dark" : "light"); } catch {}
}
"""

THEME_BOOT_JS = """
() => {
  try {
    if (localStorage.getItem("style-b-theme") === "dark") {
      document.documentElement.classList.add("style-b-dark");
    }
  } catch {}
}
"""


def _format_assistant_md(content: str, tools_used: list[str] | None = None, sources: list[str] | None = None) -> str:
    parts: list[str] = []
    if tools_used:
        badges = " ".join(f"`{TOOL_LABELS.get(t, t)}`" for t in tools_used)
        parts.append(f"**Tools:** {badges}")
    if content:
        parts.append(content)
    if sources:
        cited = " · ".join(f"`{s}`" for s in sources)
        parts.append(f"---\n*Sources: {cited}*")
    return "\n\n".join(parts).strip() or "_(No response)_"


def _to_chatbot_history(raw_messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    history: list[dict[str, str]] = []
    for msg in raw_messages:
        role = msg.get("role")
        if role == "user":
            history.append({"role": "user", "content": msg.get("content", "")})
        elif role == "assistant":
            history.append(
                {
                    "role": "assistant",
                    "content": _format_assistant_md(
                        msg.get("content", ""),
                        msg.get("tools_used"),
                        msg.get("sources"),
                    ),
                }
            )
    return history


def _chat_choices(user_id: int) -> tuple[list[tuple[str, int]], int | None]:
    chats = list_chats(user_id)
    choices = [(c["title"], c["id"]) for c in chats]
    return choices, (chats[0]["id"] if chats else None)


def _doc_choices(user_id: int) -> list[tuple[str, int]]:
    return [(f"{d['filename']} ({d['chunk_count']} chunks)", d["id"]) for d in list_documents(user_id)]


def _memory_preview(user_id: int) -> str:
    mem = get_user_memory(user_id).strip()
    return mem if mem else "_No shared memory saved yet. Chat naturally and key takeaways will appear here._"


def _enter_workspace(user: dict[str, Any]):
    user_id = user["id"]
    choices, active_id = _chat_choices(user_id)
    if active_id is None:
        chat = create_chat(user_id, "New Chat")
        active_id = chat["id"]
        choices = [(f"{chat['title']} (#{chat['id']})", chat["id"])]
    history = _to_chatbot_history(get_thread_messages(user_id, active_id))
    docs = _doc_choices(user_id)
    return (
        user,
        active_id,
        gr.update(visible=False),
        gr.update(visible=True),
        f"Signed in as **{user['username']}**",
        gr.update(choices=choices, value=active_id),
        history,
        gr.update(choices=docs, value=docs[0][1] if docs else None),
        f"**{len(docs)}** doc(s) indexed",
        _memory_preview(user_id),
        "",
        "",
        "",
    )


def handle_signin(username: str, password: str):
    user = authenticate_user(username, password)
    if not user:
        return (
            None,
            None,
            gr.update(visible=True),
            gr.update(visible=False),
            "",
            gr.update(),
            [],
            gr.update(),
            "",
            "",
            "⚠️ Invalid username or password.",
            gr.update(),
            gr.update(),
        )
    return _enter_workspace(user)


def handle_signup(username: str, password: str):
    try:
        user = create_user(username, password)
    except ValueError as exc:
        return (
            None,
            None,
            gr.update(visible=True),
            gr.update(visible=False),
            "",
            gr.update(),
            [],
            gr.update(),
            "",
            "",
            f"⚠️ {exc}",
            gr.update(),
            gr.update(),
        )
    return _enter_workspace(user)


def handle_logout():
    return (
        None,
        None,
        gr.update(visible=True),
        gr.update(visible=False),
        "",
        gr.update(choices=[], value=None),
        [],
        gr.update(choices=[], value=None),
        "0 doc(s) indexed",
        "",
        "",
        "",
        "",
    )


def handle_new_chat(user: dict[str, Any] | None):
    if not user:
        return None, gr.update(), []
    chat = create_chat(user["id"], "New Chat")
    choices, _ = _chat_choices(user["id"])
    return chat["id"], gr.update(choices=choices, value=chat["id"]), []


def handle_select_chat(user: dict[str, Any] | None, chat_id: int | None):
    if not user or chat_id is None:
        return None, [], _memory_preview(user["id"]) if user else ""
    if not get_chat(user["id"], int(chat_id)):
        return None, [], _memory_preview(user["id"])
    history = _to_chatbot_history(get_thread_messages(user["id"], int(chat_id)))
    return int(chat_id), history, _memory_preview(user["id"])


def handle_delete_chat(user: dict[str, Any] | None, chat_id: int | None):
    if not user:
        return None, gr.update(), []
    user_id = user["id"]
    if chat_id is not None and delete_chat(user_id, int(chat_id)):
        delete_thread_history(user_id, int(chat_id))
    choices, new_active = _chat_choices(user_id)
    if new_active is None:
        chat = create_chat(user_id, "New Chat")
        new_active = chat["id"]
        choices = [(chat["title"], chat["id"])]
    history = _to_chatbot_history(get_thread_messages(user_id, new_active))
    return new_active, gr.update(choices=choices, value=new_active), history


def handle_upload_doc(user: dict[str, Any] | None, file_path: str | None):
    if not user or not file_path:
        return gr.update(), gr.update(), "", None
    user_id = user["id"]
    try:
        rec = index_user_file(user_id, file_path, Path(file_path).name)
        status = f"✅ Indexed **{rec['filename']}** ({rec['chunk_count']} chunks)"
    except Exception as exc:
        status = f"⚠️ {exc}"
    docs = _doc_choices(user_id)
    return (
        gr.update(choices=docs, value=docs[0][1] if docs else None),
        f"**{len(docs)}** doc(s) indexed",
        status,
        None,
    )


def handle_delete_doc(user: dict[str, Any] | None, doc_id: int | None):
    if not user or doc_id is None:
        return gr.update(), gr.update(), "Select a document to delete."
    user_id = user["id"]
    deleted = delete_user_document(user_id, int(doc_id))
    docs = _doc_choices(user_id)
    status = "🗑️ Document deleted." if deleted else "⚠️ Document not found."
    return (
        gr.update(choices=docs, value=docs[0][1] if docs else None),
        f"**{len(docs)}** doc(s) indexed",
        status,
    )


def handle_send(
    user: dict[str, Any] | None,
    chat_id: int | None,
    message: str,
    history: list[dict[str, str]] | None,
) -> Iterator[tuple[str, list[dict[str, str]], Any, int | None, str]]:
    text = (message or "").strip()
    msgs = list(history or [])
    if not user or not text:
        yield "", msgs, gr.update(), chat_id, _memory_preview(user["id"]) if user else ""
        return

    user_id = user["id"]
    if chat_id is None or not get_chat(user_id, int(chat_id)):
        chat = create_chat(user_id, "New Chat")
        chat_id = chat["id"]
    else:
        chat_id = int(chat_id)

    current_chat = get_chat(user_id, chat_id)
    new_title = text[:45].strip() if current_chat and current_chat["title"] == "New Chat" else None
    touch_chat(user_id, chat_id, title=new_title)

    msgs.append({"role": "user", "content": text})
    msgs.append({"role": "assistant", "content": "_Thinking..._"})
    choices, _ = _chat_choices(user_id)
    yield "", list(msgs), gr.update(choices=choices, value=chat_id), chat_id, gr.update()

    reply_buf = ""
    tools_used: list[str] = []
    sources: list[str] = []
    try:
        for event in stream_agent(user_id, chat_id, text):
            etype = event.get("type")
            if etype == "tool":
                name = event.get("name", "")
                if name and name not in tools_used:
                    tools_used.append(name)
                msgs[-1] = {
                    "role": "assistant",
                    "content": _format_assistant_md(reply_buf or "_Using tool..._", tools_used, sources),
                }
                yield gr.update(), list(msgs), gr.update(), chat_id, gr.update()
            elif etype == "token":
                reply_buf += event.get("text", "")
                msgs[-1] = {
                    "role": "assistant",
                    "content": _format_assistant_md(reply_buf, tools_used, sources),
                }
                yield gr.update(), list(msgs), gr.update(), chat_id, gr.update()
            elif etype == "done":
                reply_buf = event.get("reply", reply_buf)
                tools_used = event.get("tools_used", tools_used)
                sources = event.get("sources", sources)
                msgs[-1] = {
                    "role": "assistant",
                    "content": _format_assistant_md(reply_buf, tools_used, sources),
                }
                choices, _ = _chat_choices(user_id)
                yield gr.update(), list(msgs), gr.update(choices=choices, value=chat_id), chat_id, _memory_preview(user_id)
            elif etype == "error":
                msgs[-1] = {
                    "role": "assistant",
                    "content": f"⚠️ {event.get('message', 'Something went wrong.')}",
                }
                yield gr.update(), list(msgs), gr.update(), chat_id, gr.update()
    except Exception as exc:
        msgs[-1] = {"role": "assistant", "content": f"⚠️ {exc}"}
        yield gr.update(), list(msgs), gr.update(), chat_id, gr.update()


with gr.Blocks(title="AI Agent RAG Chatbot") as demo:
    user_state = gr.State(None)
    active_chat_state = gr.State(None)

    # ---------------- Auth View ----------------
    with gr.Column(visible=True, elem_classes=["auth-wrap", "bento-card"]) as auth_view:
        gr.HTML(
            "<div class='brand-row' style='margin-bottom:16px;'>"
            "<p class='brand-title' style='font-size:21px;'>AI Agent Workspace</p>"
            f"<p class='brand-sub'>Private RAG · Free Tools · Common Memory · {MODEL_LABEL}</p>"
            "</div>"
        )
        with gr.Tabs():
            with gr.Tab("Sign In"):
                si_user = gr.Textbox(label="Username", placeholder="Enter your username")
                si_pass = gr.Textbox(label="Password", type="password", placeholder="Enter your password")
                si_btn = gr.Button("Sign In", variant="primary")
            with gr.Tab("Create Account"):
                su_user = gr.Textbox(label="Username", placeholder="Choose a username")
                su_pass = gr.Textbox(label="Password", type="password", placeholder="Min 4 characters")
                su_btn = gr.Button("Create Account", variant="primary")
        auth_error = gr.Markdown("")
        auth_theme_btn = gr.Button("Toggle Light / Dark", size="sm", variant="secondary", elem_classes=["theme-btn"])

    # ---------------- Workspace View ----------------
    with gr.Column(visible=False) as workspace_view:
        with gr.Row(elem_classes=["bento-header"]):
            gr.HTML(
                "<div class='brand-row'>"
                "<p class='brand-title'>AI Agent Workspace</p>"
                f"<p class='brand-sub'>{MODEL_LABEL} · Private RAG · Cross-Chat Memory</p>"
                "</div>"
            )
            with gr.Row(elem_classes=["header-actions"]):
                user_banner = gr.Markdown("", elem_classes=["user-chip"])
                theme_btn = gr.Button("Light / Dark", size="sm", variant="secondary", elem_classes=["theme-btn"])
                logout_btn = gr.Button("Sign Out", size="sm", variant="secondary")

        with gr.Row():
            # Sidebar
            with gr.Column(scale=1, min_width=310, elem_classes=["bento-card"]):
                new_chat_btn = gr.Button("+ New Chat", variant="primary")
                chat_selector = gr.Dropdown(label="Your Chats", choices=[], value=None, interactive=True)
                del_chat_btn = gr.Button("Delete Selected Chat", size="sm", variant="secondary")

                with gr.Accordion("Private Knowledge Base", open=True):
                    doc_count_md = gr.Markdown("0 doc(s) indexed")
                    upload_file = gr.File(
                        label="Upload .pdf, .txt, .md, or .docx",
                        file_types=sorted(ALLOWED_EXTENSIONS),
                        type="filepath",
                        elem_classes=["kb-upload"],
                    )
                    upload_status = gr.Markdown("")
                    doc_selector = gr.Dropdown(label="Uploaded Documents", choices=[], value=None, interactive=True)
                    del_doc_btn = gr.Button("Delete Selected Doc", size="sm", variant="secondary")

                with gr.Accordion("Common Memory (Cross-Chat)", open=False):
                    memory_md = gr.Markdown("")
                    refresh_mem_btn = gr.Button("Refresh Memory", size="sm", variant="secondary")

                gr.HTML(
                    "<div class='tool-pills'>"
                    + "".join(f"<span class='tool-pill'>{label}</span>" for label in TOOL_LABELS.values())
                    + "</div>"
                )

            # Main Chat Pane
            with gr.Column(scale=3, elem_classes=["bento-card", "bento-chat"]):
                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=520,
                    placeholder="Ask about your uploaded documents, search the web, check weather, calculate math, or read a URL.",
                )
                with gr.Row(elem_classes=["composer-row"]):
                    msg_box = gr.Textbox(
                        placeholder="Ask anything... (Enter to send)",
                        show_label=False,
                        scale=6,
                        container=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1, min_width=90)

    # Auth wiring
    auth_outputs = [
        user_state,
        active_chat_state,
        auth_view,
        workspace_view,
        user_banner,
        chat_selector,
        chatbot,
        doc_selector,
        doc_count_md,
        memory_md,
        auth_error,
        si_pass,
        su_pass,
    ]
    si_btn.click(handle_signin, [si_user, si_pass], auth_outputs)
    si_pass.submit(handle_signin, [si_user, si_pass], auth_outputs)
    su_btn.click(handle_signup, [su_user, su_pass], auth_outputs)
    su_pass.submit(handle_signup, [su_user, su_pass], auth_outputs)
    logout_btn.click(handle_logout, None, auth_outputs)

    # Chat wiring
    new_chat_btn.click(handle_new_chat, [user_state], [active_chat_state, chat_selector, chatbot])
    chat_selector.input(handle_select_chat, [user_state, chat_selector], [active_chat_state, chatbot, memory_md])
    del_chat_btn.click(handle_delete_chat, [user_state, chat_selector], [active_chat_state, chat_selector, chatbot])

    send_btn.click(
        handle_send,
        [user_state, active_chat_state, msg_box, chatbot],
        [msg_box, chatbot, chat_selector, active_chat_state, memory_md],
        show_progress="hidden",
    )
    msg_box.submit(
        handle_send,
        [user_state, active_chat_state, msg_box, chatbot],
        [msg_box, chatbot, chat_selector, active_chat_state, memory_md],
        show_progress="hidden",
    )

    # Docs & Memory wiring
    upload_file.upload(
        handle_upload_doc,
        [user_state, upload_file],
        [doc_selector, doc_count_md, upload_status, upload_file],
    )
    del_doc_btn.click(
        handle_delete_doc,
        [user_state, doc_selector],
        [doc_selector, doc_count_md, upload_status],
    )
    refresh_mem_btn.click(
        lambda u: _memory_preview(u["id"]) if u else "",
        [user_state],
        [memory_md],
    )
    theme_btn.click(None, None, None, js=THEME_TOGGLE_JS)
    auth_theme_btn.click(None, None, None, js=THEME_TOGGLE_JS)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        theme=gr.themes.Base(primary_hue="orange", neutral_hue="stone"),
        css=CUSTOM_CSS,
        js=THEME_BOOT_JS,
    )
