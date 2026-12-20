---
title: AI Agent RAG Chatbot
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12
app_file: app.py
---

# AI Agent RAG Chatbot

A **Gradio + LangChain** multi-user AI agent workspace hosted free on Hugging Face Spaces.

- **Per-user accounts** (Sign In / Create Account) with isolated chats, private documents, and memory
- **Private RAG** (`.pdf`, `.txt`, `.md`, `.docx`) with FAISS vector search and source citations
- **Cross-chat Common Memory** that summarizes important takeaways across all chats for each user
- **Free built-in tools**: Docs search, DuckDuckGo web search, Wikipedia, Open-Meteo weather, safe calculator, webpage reader

## Space Secrets & Variables

Set these in **Space → Settings → Variables and secrets**:

| Name | Type | Description |
| --- | --- | --- |
| `GOOGLE_API_KEY` | Secret | Your Google Gemini API key (`GEMINI_API_KEY` also works locally). |
| `GEMINI_MODEL` | Variable | Optional model override (default: `gemini-3.5-flash-lite`). |

## Free-Tier Notes

- Free Spaces sleep when idle and wake on the next visit.
- Local SQLite data (`data/`) resets if the Space rebuilds.
