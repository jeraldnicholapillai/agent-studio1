"""
Agent Studio - FastAPI backend.

A single-process, lightweight backend exposing REST endpoints for:
 - Azure OpenAI configuration management
 - RAG collection / document management (ChromaDB)
 - Chatbot Builder
 - Agent Builder
 - AI Chat (with RAG citations and tool-using agents)

Designed to run comfortably on a 2019 Intel MacBook Pro (16GB RAM) with
`uvicorn backend.main:app --reload`.
"""
import json
import os
import shutil
import uuid

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

from . import database as db
from . import azure_client
from . import document_processor
from . import vector_store
from . import agent_tools

db.init_db()

app = FastAPI(title="Agent Studio API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "uploads"
)
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class AzureConfigIn(BaseModel):
    name: str
    endpoint: str
    api_key: str
    api_version: str = "2024-06-01"
    chat_deployment: str = ""
    embedding_deployment: str = ""


class AzureConfigOut(BaseModel):
    id: int
    name: str
    endpoint: str
    api_key: str
    api_version: str
    chat_deployment: str
    embedding_deployment: str
    is_active: bool

    class Config:
        from_attributes = True


class RAGCollectionIn(BaseModel):
    name: str
    description: str = ""
    chunk_size: int = 1000
    chunk_overlap: int = 150


class RAGCollectionOut(BaseModel):
    id: int
    name: str
    description: str
    chroma_collection_name: str
    chunk_size: int
    chunk_overlap: int

    class Config:
        from_attributes = True


class DocumentOut(BaseModel):
    id: int
    filename: str
    file_type: str
    chunk_count: int

    class Config:
        from_attributes = True


class ChatbotIn(BaseModel):
    name: str
    description: str = ""
    system_prompt: str = "You are a helpful assistant."
    temperature: float = 0.7
    max_tokens: int = 800
    top_p: float = 1.0
    use_rag: bool = False
    rag_collection_id: int | None = None
    top_k: int = 4
    azure_config_id: int | None = None


class ChatbotOut(BaseModel):
    id: int
    name: str
    description: str
    system_prompt: str
    temperature: float
    max_tokens: int
    top_p: float
    use_rag: bool
    rag_collection_id: int | None
    top_k: int
    azure_config_id: int | None

    class Config:
        from_attributes = True


class AgentIn(BaseModel):
    name: str
    description: str = ""
    chatbot_id: int
    instructions: str = ""
    tools: list[str] = []
    max_iterations: int = 5


class AgentOut(BaseModel):
    id: int
    name: str
    description: str
    chatbot_id: int
    instructions: str
    tools: list[str]
    max_iterations: int

    class Config:
        from_attributes = True


class ChatSessionIn(BaseModel):
    name: str = "New Chat"
    target_type: str  # "chatbot" | "agent"
    target_id: int


class ChatSessionOut(BaseModel):
    id: int
    name: str
    target_type: str
    target_id: int

    class Config:
        from_attributes = True


class ChatMessageIn(BaseModel):
    content: str


class ChatMessageOut(BaseModel):
    id: int
    role: str
    content: str
    citations: list[dict]

    class Config:
        from_attributes = True


# ---------------------------------------------------------------------------
# Azure Configuration endpoints
# ---------------------------------------------------------------------------

@app.get("/api/config", response_model=list[AzureConfigOut])
def list_configs(session: Session = Depends(db.get_db)):
    return session.query(db.AzureConfig).all()


@app.post("/api/config", response_model=AzureConfigOut)
def create_config(payload: AzureConfigIn, session: Session = Depends(db.get_db)):
    cfg = db.AzureConfig(**payload.model_dump())
    # First config becomes active automatically
    if session.query(db.AzureConfig).count() == 0:
        cfg.is_active = True
    session.add(cfg)
    session.commit()
    session.refresh(cfg)
    return cfg


@app.put("/api/config/{config_id}", response_model=AzureConfigOut)
def update_config(config_id: int, payload: AzureConfigIn, session: Session = Depends(db.get_db)):
    cfg = session.get(db.AzureConfig, config_id)
    if not cfg:
        raise HTTPException(404, "Config not found")
    for key, value in payload.model_dump().items():
        setattr(cfg, key, value)
    session.commit()
    session.refresh(cfg)
    return cfg


@app.delete("/api/config/{config_id}")
def delete_config(config_id: int, session: Session = Depends(db.get_db)):
    cfg = session.get(db.AzureConfig, config_id)
    if not cfg:
        raise HTTPException(404, "Config not found")
    session.delete(cfg)
    session.commit()
    return {"status": "deleted"}


@app.post("/api/config/{config_id}/activate", response_model=AzureConfigOut)
def activate_config(config_id: int, session: Session = Depends(db.get_db)):
    cfg = session.get(db.AzureConfig, config_id)
    if not cfg:
        raise HTTPException(404, "Config not found")
    session.query(db.AzureConfig).update({db.AzureConfig.is_active: False})
    cfg.is_active = True
    session.commit()
    session.refresh(cfg)
    return cfg


@app.post("/api/config/{config_id}/test")
def test_config(config_id: int, session: Session = Depends(db.get_db)):
    cfg = session.get(db.AzureConfig, config_id)
    if not cfg:
        raise HTTPException(404, "Config not found")
    return azure_client.test_connection(cfg)


# ---------------------------------------------------------------------------
# RAG Collection endpoints
# ---------------------------------------------------------------------------

@app.get("/api/rag/collections", response_model=list[RAGCollectionOut])
def list_collections(session: Session = Depends(db.get_db)):
    return session.query(db.RAGCollection).all()


@app.post("/api/rag/collections", response_model=RAGCollectionOut)
def create_collection(payload: RAGCollectionIn, session: Session = Depends(db.get_db)):
    existing = session.query(db.RAGCollection).filter(db.RAGCollection.name == payload.name).first()
    if existing:
        raise HTTPException(400, "A collection with this name already exists")

    chroma_name = f"col_{uuid.uuid4().hex[:12]}"
    collection = db.RAGCollection(
        name=payload.name,
        description=payload.description,
        chroma_collection_name=chroma_name,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )
    session.add(collection)
    session.commit()
    session.refresh(collection)
    vector_store.get_or_create_collection(chroma_name)
    return collection


@app.delete("/api/rag/collections/{collection_id}")
def delete_collection(collection_id: int, session: Session = Depends(db.get_db)):
    collection = session.get(db.RAGCollection, collection_id)
    if not collection:
        raise HTTPException(404, "Collection not found")
    vector_store.delete_collection(collection.chroma_collection_name)
    session.delete(collection)
    session.commit()
    return {"status": "deleted"}


@app.get("/api/rag/collections/{collection_id}/documents", response_model=list[DocumentOut])
def list_documents(collection_id: int, session: Session = Depends(db.get_db)):
    return session.query(db.Document).filter(db.Document.collection_id == collection_id).all()


@app.post("/api/rag/collections/{collection_id}/upload", response_model=DocumentOut)
def upload_document(collection_id: int, file: UploadFile = File(...), session: Session = Depends(db.get_db)):
    collection = session.get(db.RAGCollection, collection_id)
    if not collection:
        raise HTTPException(404, "Collection not found")

    file_ext = file.filename.split(".")[-1].lower()
    if file_ext not in ("pdf", "docx", "pptx", "txt"):
        raise HTTPException(400, f"Unsupported file type: {file_ext}")

    # Save upload to disk
    safe_name = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    file_path = os.path.join(UPLOAD_DIR, safe_name)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Extract & chunk
    blocks = document_processor.extract_text(file_path, file_ext)
    chunks = document_processor.chunk_text(blocks, collection.chunk_size, collection.chunk_overlap)
    if not chunks:
        raise HTTPException(400, "No extractable text found in document")

    # Create document record first to get an id for metadata
    document = db.Document(
        collection_id=collection.id,
        filename=file.filename,
        file_type=file_ext,
        chunk_count=len(chunks),
    )
    session.add(document)
    session.commit()
    session.refresh(document)

    # Embed & store in Chroma
    texts = [c["text"] for c in chunks]
    embeddings = azure_client.embed_texts(session, texts)
    ids = [f"{document.id}_{i}" for i in range(len(chunks))]
    metadatas = [
        {"source": file.filename, "page": c["page"], "document_id": document.id}
        for c in chunks
    ]
    vector_store.add_chunks(collection.chroma_collection_name, ids, texts, embeddings, metadatas)

    return document


@app.delete("/api/rag/documents/{document_id}")
def delete_document(document_id: int, session: Session = Depends(db.get_db)):
    document = session.get(db.Document, document_id)
    if not document:
        raise HTTPException(404, "Document not found")
    collection = session.get(db.RAGCollection, document.collection_id)
    if collection:
        vector_store.delete_by_document(collection.chroma_collection_name, document.id)
    session.delete(document)
    session.commit()
    return {"status": "deleted"}


class SearchIn(BaseModel):
    query: str
    top_k: int = 4


@app.post("/api/rag/collections/{collection_id}/search")
def search_collection(collection_id: int, payload: SearchIn, session: Session = Depends(db.get_db)):
    collection = session.get(db.RAGCollection, collection_id)
    if not collection:
        raise HTTPException(404, "Collection not found")
    embedding = azure_client.embed_texts(session, [payload.query])[0]
    results = vector_store.query(collection.chroma_collection_name, embedding, payload.top_k)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]
    return [
        {"text": d, "metadata": m, "distance": dist}
        for d, m, dist in zip(docs, metas, dists)
    ]
@app.get("/api/rag/collections/{collection_id}/chunks")
def list_chunks(collection_id: int, limit: int = 50, offset: int = 0, session: Session = Depends(db.get_db)):
    collection = session.get(db.RAGCollection, collection_id)
    if not collection:
        raise HTTPException(404, "Collection not found")
    total = vector_store.count_chunks(collection.chroma_collection_name)
    result = vector_store.get_all_chunks(collection.chroma_collection_name, limit=limit, offset=offset)
    chunks = [
        {"id": cid, "text": doc, "metadata": meta}
        for cid, doc, meta in zip(
            result.get("ids", []), result.get("documents", []), result.get("metadatas", [])
        )
    ]
    return {"total": total, "chunks": chunks}

# ---------------------------------------------------------------------------
# Chatbot Builder endpoints
# ---------------------------------------------------------------------------

@app.get("/api/chatbots", response_model=list[ChatbotOut])
def list_chatbots(session: Session = Depends(db.get_db)):
    return session.query(db.Chatbot).all()


@app.post("/api/chatbots", response_model=ChatbotOut)
def create_chatbot(payload: ChatbotIn, session: Session = Depends(db.get_db)):
    existing = session.query(db.Chatbot).filter(db.Chatbot.name == payload.name).first()
    if existing:
        raise HTTPException(400, "A chatbot with this name already exists")
    chatbot = db.Chatbot(**payload.model_dump())
    session.add(chatbot)
    session.commit()
    session.refresh(chatbot)
    return chatbot


@app.put("/api/chatbots/{chatbot_id}", response_model=ChatbotOut)
def update_chatbot(chatbot_id: int, payload: ChatbotIn, session: Session = Depends(db.get_db)):
    chatbot = session.get(db.Chatbot, chatbot_id)
    if not chatbot:
        raise HTTPException(404, "Chatbot not found")
    for key, value in payload.model_dump().items():
        setattr(chatbot, key, value)
    session.commit()
    session.refresh(chatbot)
    return chatbot


@app.delete("/api/chatbots/{chatbot_id}")
def delete_chatbot(chatbot_id: int, session: Session = Depends(db.get_db)):
    chatbot = session.get(db.Chatbot, chatbot_id)
    if not chatbot:
        raise HTTPException(404, "Chatbot not found")
    session.delete(chatbot)
    session.commit()
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# Agent Builder endpoints
# ---------------------------------------------------------------------------

@app.get("/api/agents", response_model=list[AgentOut])
def list_agents(session: Session = Depends(db.get_db)):
    agents = session.query(db.Agent).all()
    return [_agent_to_out(a) for a in agents]


def _agent_to_out(agent: db.Agent) -> AgentOut:
    return AgentOut(
        id=agent.id,
        name=agent.name,
        description=agent.description,
        chatbot_id=agent.chatbot_id,
        instructions=agent.instructions,
        tools=json.loads(agent.tools or "[]"),
        max_iterations=agent.max_iterations,
    )


@app.post("/api/agents", response_model=AgentOut)
def create_agent(payload: AgentIn, session: Session = Depends(db.get_db)):
    existing = session.query(db.Agent).filter(db.Agent.name == payload.name).first()
    if existing:
        raise HTTPException(400, "An agent with this name already exists")
    agent = db.Agent(
        name=payload.name,
        description=payload.description,
        chatbot_id=payload.chatbot_id,
        instructions=payload.instructions,
        tools=json.dumps(payload.tools),
        max_iterations=payload.max_iterations,
    )
    session.add(agent)
    session.commit()
    session.refresh(agent)
    return _agent_to_out(agent)


@app.put("/api/agents/{agent_id}", response_model=AgentOut)
def update_agent(agent_id: int, payload: AgentIn, session: Session = Depends(db.get_db)):
    agent = session.get(db.Agent, agent_id)
    if not agent:
        raise HTTPException(404, "Agent not found")
    agent.name = payload.name
    agent.description = payload.description
    agent.chatbot_id = payload.chatbot_id
    agent.instructions = payload.instructions
    agent.tools = json.dumps(payload.tools)
    agent.max_iterations = payload.max_iterations
    session.commit()
    session.refresh(agent)
    return _agent_to_out(agent)


@app.delete("/api/agents/{agent_id}")
def delete_agent(agent_id: int, session: Session = Depends(db.get_db)):
    agent = session.get(db.Agent, agent_id)
    if not agent:
        raise HTTPException(404, "Agent not found")
    session.delete(agent)
    session.commit()
    return {"status": "deleted"}


@app.get("/api/tools")
def list_available_tools():
    return list(agent_tools.TOOL_DEFINITIONS.keys())


# ---------------------------------------------------------------------------
# Chat Session endpoints
# ---------------------------------------------------------------------------

@app.get("/api/chat/sessions", response_model=list[ChatSessionOut])
def list_sessions(session: Session = Depends(db.get_db)):
    return session.query(db.ChatSession).order_by(db.ChatSession.created_at.desc()).all()


@app.post("/api/chat/sessions", response_model=ChatSessionOut)
def create_session(payload: ChatSessionIn, session: Session = Depends(db.get_db)):
    chat_session = db.ChatSession(**payload.model_dump())
    session.add(chat_session)
    session.commit()
    session.refresh(chat_session)
    return chat_session


@app.delete("/api/chat/sessions/{session_id}")
def delete_session(session_id: int, session: Session = Depends(db.get_db)):
    chat_session = session.get(db.ChatSession, session_id)
    if not chat_session:
        raise HTTPException(404, "Session not found")
    session.delete(chat_session)
    session.commit()
    return {"status": "deleted"}


@app.get("/api/chat/sessions/{session_id}/messages", response_model=list[ChatMessageOut])
def list_messages(session_id: int, session: Session = Depends(db.get_db)):
    messages = session.query(db.ChatMessage).filter(db.ChatMessage.session_id == session_id).all()
    out = []
    for m in messages:
        out.append(ChatMessageOut(
            id=m.id, role=m.role, content=m.content, citations=json.loads(m.citations or "[]")
        ))
    return out


# ---------------------------------------------------------------------------
# Core chat logic
# ---------------------------------------------------------------------------

def _build_history(session: Session, session_id: int, limit: int = 20) -> list[dict]:
    messages = (
        session.query(db.ChatMessage)
        .filter(db.ChatMessage.session_id == session_id)
        .order_by(db.ChatMessage.created_at.asc())
        .all()
    )
    history = []
    for m in messages[-limit:]:
        if m.role in ("user", "assistant"):
            history.append({"role": m.role, "content": m.content})
    return history


def _retrieve_context(session: Session, chatbot: db.Chatbot, query_text: str):
    """Returns (context_text, citations_list) for a RAG-enabled chatbot."""
    if not chatbot.use_rag or not chatbot.rag_collection_id:
        return "", []

    collection = session.get(db.RAGCollection, chatbot.rag_collection_id)
    if not collection:
        return "", []

    embedding = azure_client.embed_texts(session, [query_text])[0]
    results = vector_store.query(collection.chroma_collection_name, embedding, chatbot.top_k)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    if not docs:
        return "", []

    context_parts = []
    citations = []
    for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
        source = meta.get("source", "unknown")
        page = meta.get("page", "?")
        context_parts.append(f"[{i}] (Source: {source}, page/slide {page})\n{doc}")
        citations.append({"index": i, "source": source, "page": page, "text": doc[:300]})

    context_text = "\n\n".join(context_parts)
    return context_text, citations


def _run_chatbot(session: Session, chatbot: db.Chatbot, history: list[dict], user_message: str):
    context_text, citations = _retrieve_context(session, chatbot, user_message)

    system_prompt = chatbot.system_prompt
    if context_text:
        system_prompt += (
            "\n\nUse the following retrieved context to answer the user's question. "
            "Cite sources using the bracketed numbers shown, e.g. [1]. "
            "If the context does not contain the answer, say so.\n\n"
            f"Context:\n{context_text}"
        )

    messages = [{"role": "system", "content": system_prompt}] + history + [
        {"role": "user", "content": user_message}
    ]

    response = azure_client.chat_completion(
        session, messages,
        temperature=chatbot.temperature,
        max_tokens=chatbot.max_tokens,
        top_p=chatbot.top_p,
    )
    answer = response.choices[0].message.content
    return answer, citations


def _run_agent(session: Session, agent: db.Agent, history: list[dict], user_message: str):
    chatbot = session.get(db.Chatbot, agent.chatbot_id)
    if not chatbot:
        raise HTTPException(400, "Agent's underlying chatbot was not found")

    tool_names = json.loads(agent.tools or "[]")
    tool_schemas = agent_tools.get_tool_schemas(tool_names)

    system_prompt = chatbot.system_prompt
    if agent.instructions:
        system_prompt += f"\n\nAdditional agent instructions:\n{agent.instructions}"
    if "rag_search" in tool_names:
        system_prompt += (
            "\n\nWhen you use the rag_search tool, cite the sources it returns "
            "(filename and page/slide) in your final answer."
        )

    messages = [{"role": "system", "content": system_prompt}] + history + [
        {"role": "user", "content": user_message}
    ]

    citations = []
    collection = None
    if chatbot.rag_collection_id:
        collection = session.get(db.RAGCollection, chatbot.rag_collection_id)

    for _ in range(max(1, agent.max_iterations)):
        response = azure_client.chat_completion(
            session, messages,
            temperature=chatbot.temperature,
            max_tokens=chatbot.max_tokens,
            top_p=chatbot.top_p,
            tools=tool_schemas if tool_schemas else None,
        )
        message = response.choices[0].message

        if not message.tool_calls:
            return message.content, citations

        # Append the assistant's tool-call message, then execute each tool
        messages.append({
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in message.tool_calls
            ],
        })

        for tc in message.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            if name == "calculator":
                result = agent_tools.calculator(args.get("expression", ""))
            elif name == "current_datetime":
                result = agent_tools.current_datetime()
            elif name == "rag_search":
                if not collection:
                    result = "No knowledge base is configured for this agent's chatbot."
                else:
                    query_text = args.get("query", user_message)
                    result = agent_tools.rag_search(session, collection.chroma_collection_name, query_text, chatbot.top_k)
                    # Build citations from a fresh retrieval so the UI can show them
                    _, c = _retrieve_context(session, chatbot, query_text)
                    for cite in c:
                        if cite not in citations:
                            citations.append(cite)
            else:
                result = f"Unknown tool: {name}"

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    return "I reached the maximum number of reasoning steps without a final answer.", citations


@app.post("/api/chat/sessions/{session_id}/messages")
def send_message(session_id: int, payload: ChatMessageIn, session: Session = Depends(db.get_db)):
    chat_session = session.get(db.ChatSession, session_id)
    if not chat_session:
        raise HTTPException(404, "Session not found")

    history = _build_history(session, session_id)

    # Save user message
    user_msg = db.ChatMessage(session_id=session_id, role="user", content=payload.content, citations="[]")
    session.add(user_msg)
    session.commit()

    try:
        if chat_session.target_type == "agent":
            agent = session.get(db.Agent, chat_session.target_id)
            if not agent:
                raise HTTPException(404, "Agent not found")
            answer, citations = _run_agent(session, agent, history, payload.content)
        else:
            chatbot = session.get(db.Chatbot, chat_session.target_id)
            if not chatbot:
                raise HTTPException(404, "Chatbot not found")
            answer, citations = _run_chatbot(session, chatbot, history, payload.content)
    except azure_client.AzureNotConfigured as e:
        answer = f"⚠️ {e}"
        citations = []
    except Exception as e:  # noqa: BLE001
        answer = f"⚠️ Error generating response: {e}"
        citations = []

    assistant_msg = db.ChatMessage(
        session_id=session_id, role="assistant", content=answer or "",
        citations=json.dumps(citations),
    )
    session.add(assistant_msg)
    session.commit()
    session.refresh(assistant_msg)

    return ChatMessageOut(
        id=assistant_msg.id, role="assistant", content=assistant_msg.content, citations=citations,
    )


@app.get("/api/health")
def health():
    return {"status": "ok"}
