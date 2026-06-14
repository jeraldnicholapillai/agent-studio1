import streamlit as st
from utils import setup_page, api_get

setup_page("Agent Studio", icon="🧠")

st.markdown(
    "A lightweight, local-first studio for building chatbots, knowledge bases "
    "(RAG), and tool-using agents on top of **Azure OpenAI** — inspired by "
    "ChatGPT and Azure AI Studio, optimized to run comfortably on a "
    "2019 Intel MacBook Pro (16GB RAM)."
)

# --- Azure connection status -------------------------------------------------
configs = api_get("/api/config")
active = next((c for c in configs if c["is_active"]), None)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("<div class='as-card'>", unsafe_allow_html=True)
    if active:
        st.markdown(
            f"<span class='status-dot-green'>●</span> **Azure: {active['name']}**",
            unsafe_allow_html=True,
        )
        st.caption(active["endpoint"])
    else:
        st.markdown("<span class='status-dot-red'>●</span> **Azure: Not configured**", unsafe_allow_html=True)
        st.caption("Set up in Azure Configuration")
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    collections = api_get("/api/rag/collections")
    st.markdown("<div class='as-card'>", unsafe_allow_html=True)
    st.markdown(f"**📚 RAG Collections**\n\n### {len(collections)}")
    st.markdown("</div>", unsafe_allow_html=True)

with col3:
    chatbots = api_get("/api/chatbots")
    st.markdown("<div class='as-card'>", unsafe_allow_html=True)
    st.markdown(f"**🤖 Chatbots**\n\n### {len(chatbots)}")
    st.markdown("</div>", unsafe_allow_html=True)

with col4:
    agents = api_get("/api/agents")
    st.markdown("<div class='as-card'>", unsafe_allow_html=True)
    st.markdown(f"**🧩 Agents**\n\n### {len(agents)}")
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

st.subheader("Getting started")
st.markdown(
    """
1. **⚙️ Azure Configuration** — add your Azure OpenAI endpoint, API key, and
   deployment names for chat + embedding models. Test the connection.
2. **📚 RAG Builder** — create a knowledge base, upload PDFs/DOCX/PPTX/TXT,
   and let Agent Studio chunk + embed them into a local ChromaDB collection.
3. **🤖 Chatbot Builder** — define a persona (system prompt, temperature,
   token limits) and optionally attach a RAG collection for grounded answers.
4. **🧩 Agent Builder** — wrap a chatbot with tools (knowledge search,
   calculator, date/time) and give it task instructions.
5. **💬 AI Chat** — chat with any chatbot or agent. Grounded answers include
   clickable source citations.
"""
)

st.divider()
st.caption(
    "All data is stored locally in SQLite (`data/app.db`) and ChromaDB "
    "(`data/chroma_db/`). No Docker, Kubernetes, or external infrastructure "
    "required for local development. The same backend can later be deployed "
    "to Azure App Service or a VM."
)
