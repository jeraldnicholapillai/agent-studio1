# Agent Studio (Lite)

A lightweight, local-first **Agent Studio** for building chatbots, RAG
knowledge bases, and tool-using agents on top of **Azure OpenAI** —
designed to run comfortably on a **2019 Intel MacBook Pro (16GB RAM)**,
with a UI inspired by ChatGPT and Azure AI Studio.

## Stack

| Layer        | Technology                                   |
|--------------|-----------------------------------------------|
| Frontend     | Streamlit (multipage app)                     |
| Backend API  | FastAPI + Uvicorn                             |
| Database     | SQLite (configs, chatbots, agents, chat history) |
| Vector store | ChromaDB (local, persistent, on-disk)         |
| LLM / Embeddings | Azure OpenAI (fully UI-configurable)      |
| File parsing | pypdf, python-docx, python-pptx               |

No Docker, Kubernetes, RabbitMQ, Spark, or Milvus — everything runs as two
plain Python processes.

## Project layout

```
agent-studio/
├── backend/
│   ├── main.py              # FastAPI app & all REST endpoints
│   ├── database.py          # SQLAlchemy models (SQLite)
│   ├── azure_client.py      # Azure OpenAI client (chat + embeddings)
│   ├── document_processor.py# PDF/DOCX/PPTX/TXT extraction + chunking
│   ├── vector_store.py       # ChromaDB wrapper
│   └── agent_tools.py        # Built-in agent tools (rag_search, calculator, datetime)
├── frontend/
│   ├── Home.py                # Landing page / dashboard
│   ├── utils.py                # API client + shared styling
│   └── pages/
│       ├── 1_⚙️_Azure_Configuration.py
│       ├── 2_📚_RAG_Builder.py
│       ├── 3_🤖_Chatbot_Builder.py
│       ├── 4_🧩_Agent_Builder.py
│       └── 5_💬_AI_Chat.py
├── data/
│   ├── app.db          # SQLite database (created on first run)
│   ├── chroma_db/       # ChromaDB persistent storage
│   └── uploads/         # Uploaded source documents
├── requirements.txt
└── run.sh                # Convenience launcher (backend + frontend)
```

## Setup (local, macOS)

```bash
cd agent-studio

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

## Running

```bash
./run.sh
```

This starts:
- FastAPI backend at **http://localhost:8000** (interactive docs at `/docs`)
- Streamlit frontend at **http://localhost:8501**

To run them separately (e.g. for debugging):

```bash
# Terminal 1
uvicorn backend.main:app --reload --port 8000

# Terminal 2
streamlit run frontend/Home.py
```

The frontend talks to the backend via `AGENT_STUDIO_API_URL`
(defaults to `http://localhost:8000`). Override it if you deploy the
backend elsewhere:

```bash
export AGENT_STUDIO_API_URL="https://my-backend.azurewebsites.net"
streamlit run frontend/Home.py
```

## Using the app

1. **⚙️ Azure Configuration** — add one or more Azure OpenAI connection
   profiles (endpoint, API key, API version, chat deployment name,
   embedding deployment name). Activate one and test the connection.
   Everything is editable from the UI — no `.env` files required.

2. **📚 RAG Builder** — create a named collection (a ChromaDB collection
   under the hood), set chunk size/overlap, and upload PDF, DOCX, PPTX, or
   TXT files. Each file is parsed, chunked, embedded via the active Azure
   OpenAI embedding deployment, and stored locally in `data/chroma_db/`.
   Use "Test retrieval" to sanity-check search results before wiring the
   collection into a chatbot.

3. **🤖 Chatbot Builder** — define a system prompt, temperature, max
   tokens, top-p, and (optionally) attach a RAG collection with a
   configurable "top K" retrieval count. You can also pin a chatbot to a
   specific Azure connection profile if you've configured more than one.

4. **🧩 Agent Builder** — wrap a chatbot with tools:
   - `rag_search` — searches the chatbot's linked knowledge base
   - `calculator` — safe arithmetic evaluation
   - `current_datetime` — current date/time
   Agents run an iterative function-calling loop (configurable max steps)
   using Azure OpenAI tool calling.

5. **💬 AI Chat** — a ChatGPT-style interface. Start a new conversation
   with any chatbot or agent, manage multiple conversation threads in the
   sidebar, and view source citations (filename + page/slide number)
   attached to grounded responses.

## How RAG citations work

When a RAG-enabled chatbot answers, the backend:
1. Embeds the user's question with the active Azure embedding deployment.
2. Retrieves the top-K most similar chunks from the linked ChromaDB
   collection.
3. Injects the retrieved chunks into the system prompt as numbered
   `[1] (Source: file.pdf, page/slide 3)` blocks and asks the model to
   cite them.
4. Returns the citations alongside the answer so the UI can render a
   "Sources" panel with the source filename, page/slide number, and a
   text preview.

## Performance notes (16GB Intel MacBook Pro)

- ChromaDB runs embedded/local (no separate server) and persists to disk —
  memory footprint stays small for typical knowledge bases (thousands of
  chunks).
- All embedding and chat inference happens via the Azure OpenAI API, so the
  local machine does **no** GPU/CPU-heavy model inference.
- SQLite is used for all structured data — zero setup, single file.
- Keep individual uploaded documents to a reasonable size; very large PDFs
  (1000+ pages) will take longer to embed due to API call volume, not local
  compute.

## Deploying to Azure

The backend (`backend/`) is a standard FastAPI app and can be deployed as-is to:

- **Azure App Service (Linux, Python runtime)**:
  - Startup command: `uvicorn backend.main:app --host 0.0.0.0 --port 8000`
  - Mount a persistent storage path (Azure Files) for `data/` so SQLite +
    ChromaDB persist across restarts.

- **Azure VM**: install the same `requirements.txt`, run via
  `systemd` services or a process manager (e.g. `pm2`, `supervisord`) for
  both `uvicorn` and `streamlit`.

The Streamlit frontend can be deployed similarly as a second App
Service/VM process, pointed at the backend via `AGENT_STUDIO_API_URL`.

For larger-scale production deployments, consider swapping SQLite for
Azure Database for PostgreSQL and ChromaDB for Azure AI Search — the
backend's data-access layer (`database.py`, `vector_store.py`) is isolated
to make that swap straightforward later.

## Security notes

- API keys are stored in plaintext in the local SQLite database for
  simplicity in this lightweight local-dev setup. For any shared or
  production deployment, encrypt secrets at rest (e.g. Azure Key Vault)
  and restrict access to `data/app.db`.
- The FastAPI backend currently has no authentication — it's intended to
  be run locally or behind a private network. Add authentication before
  exposing it publicly.
