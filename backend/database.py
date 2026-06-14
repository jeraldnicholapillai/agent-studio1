"""
Database layer for Agent Studio.
Uses SQLite for lightweight local storage of all configuration:
Azure connections, chatbots, agents, RAG collections, documents, chat history.
"""
import os
import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Text, Boolean,
    DateTime, ForeignKey, Float
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(DATA_DIR, exist_ok=True)

DB_PATH = os.path.join(DATA_DIR, "app.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def now():
    return datetime.datetime.utcnow()


class AzureConfig(Base):
    """Stores one or more Azure OpenAI connection profiles."""
    __tablename__ = "azure_configs"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False, default="Default")
    endpoint = Column(String, nullable=False)
    api_key = Column(String, nullable=False)
    api_version = Column(String, nullable=False, default="2024-06-01")
    chat_deployment = Column(String, nullable=False, default="")
    embedding_deployment = Column(String, nullable=False, default="")
    is_active = Column(Boolean, default=False)
    created_at = Column(DateTime, default=now)


class RAGCollection(Base):
    """A named ChromaDB collection used for RAG retrieval."""
    __tablename__ = "rag_collections"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False, unique=True)
    description = Column(Text, default="")
    chroma_collection_name = Column(String, nullable=False, unique=True)
    chunk_size = Column(Integer, default=1000)
    chunk_overlap = Column(Integer, default=150)
    created_at = Column(DateTime, default=now)

    documents = relationship("Document", back_populates="collection", cascade="all, delete-orphan")


class Document(Base):
    """A single uploaded file that has been chunked & embedded into a collection."""
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    collection_id = Column(Integer, ForeignKey("rag_collections.id"))
    filename = Column(String, nullable=False)
    file_type = Column(String, nullable=False)
    chunk_count = Column(Integer, default=0)
    uploaded_at = Column(DateTime, default=now)

    collection = relationship("RAGCollection", back_populates="documents")


class Chatbot(Base):
    """A configured chat assistant (persona + model settings + optional RAG)."""
    __tablename__ = "chatbots"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False, unique=True)
    description = Column(Text, default="")
    system_prompt = Column(Text, default="You are a helpful assistant.")
    temperature = Column(Float, default=0.7)
    max_tokens = Column(Integer, default=800)
    top_p = Column(Float, default=1.0)
    use_rag = Column(Boolean, default=False)
    rag_collection_id = Column(Integer, ForeignKey("rag_collections.id"), nullable=True)
    top_k = Column(Integer, default=4)
    azure_config_id = Column(Integer, ForeignKey("azure_configs.id"), nullable=True)
    created_at = Column(DateTime, default=now)

    rag_collection = relationship("RAGCollection")


class Agent(Base):
    """An agent wraps a chatbot with a set of tools and an agentic loop."""
    __tablename__ = "agents"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False, unique=True)
    description = Column(Text, default="")
    chatbot_id = Column(Integer, ForeignKey("chatbots.id"))
    instructions = Column(Text, default="")
    tools = Column(Text, default="[]")  # JSON list of tool names
    max_iterations = Column(Integer, default=5)
    created_at = Column(DateTime, default=now)

    chatbot = relationship("Chatbot")


class ChatSession(Base):
    """A conversation thread, bound to either a chatbot or an agent."""
    __tablename__ = "chat_sessions"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, default="New Chat")
    target_type = Column(String, default="chatbot")  # "chatbot" or "agent"
    target_id = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=now)

    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")


class ChatMessage(Base):
    """A single message (user/assistant/tool) within a chat session."""
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("chat_sessions.id"))
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    citations = Column(Text, default="[]")  # JSON list of source citations
    created_at = Column(DateTime, default=now)

    session = relationship("ChatSession", back_populates="messages")


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
