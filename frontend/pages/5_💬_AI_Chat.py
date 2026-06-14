import streamlit as st
from utils import setup_page, api_get, api_post, api_delete, render_citations, speak_button
from streamlit_mic_recorder import speech_to_text

setup_page("AI Chat", icon="💬")

chatbots = api_get("/api/chatbots")
agents = api_get("/api/agents")
sessions = api_get("/api/chat/sessions")

if not chatbots and not agents:
    st.warning("Create a chatbot (and optionally an agent) before starting a chat.")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar: session management
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("💬 Conversations")

    if st.button("➕ New chat", use_container_width=True):
        st.session_state["show_new_chat"] = True

    if st.session_state.get("show_new_chat") or not sessions:
        with st.form("new_session_form"):
            chat_name = st.text_input("Chat name", value="New Chat")

            targets = {}
            for c in chatbots:
                targets[f"🤖 {c['name']}"] = ("chatbot", c["id"])
            for a in agents:
                targets[f"🧩 {a['name']} (agent)"] = ("agent", a["id"])

            target_choice = st.selectbox("Chat with", list(targets.keys()))

            if st.form_submit_button("Start chat", type="primary"):
                target_type, target_id = targets[target_choice]
                new_session = api_post("/api/chat/sessions", {
                    "name": chat_name or "New Chat",
                    "target_type": target_type,
                    "target_id": target_id,
                })
                st.session_state["active_session_id"] = new_session["id"]
                st.session_state["show_new_chat"] = False
                st.rerun()

    st.divider()

    chatbot_names = {c["id"]: c["name"] for c in chatbots}
    agent_names = {a["id"]: a["name"] for a in agents}

    for s in sessions:
        target_label = (
            chatbot_names.get(s["target_id"], "?") if s["target_type"] == "chatbot"
            else agent_names.get(s["target_id"], "?")
        )
        icon = "🤖" if s["target_type"] == "chatbot" else "🧩"
        is_active = st.session_state.get("active_session_id") == s["id"]

        cols = st.columns([5, 1])
        with cols[0]:
            label = f"{'➡️ ' if is_active else ''}{s['name']}"
            if st.button(label, key=f"session_{s['id']}", use_container_width=True,
                          help=f"{icon} {target_label}"):
                st.session_state["active_session_id"] = s["id"]
                st.rerun()
        with cols[1]:
            if st.button("🗑️", key=f"delete_session_{s['id']}"):
                api_delete(f"/api/chat/sessions/{s['id']}")
                if st.session_state.get("active_session_id") == s["id"]:
                    st.session_state["active_session_id"] = None
                st.rerun()

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
active_id = st.session_state.get("active_session_id")

if not active_id:
    if sessions:
        active_id = sessions[0]["id"]
        st.session_state["active_session_id"] = active_id
    else:
        st.info("Start a new chat from the sidebar.")
        st.stop()

active_session = next((s for s in sessions if s["id"] == active_id), None)
if not active_session:
    st.session_state["active_session_id"] = None
    st.rerun()

target_label = (
    next((c["name"] for c in chatbots if c["id"] == active_session["target_id"]), "?")
    if active_session["target_type"] == "chatbot"
    else next((a["name"] for a in agents if a["id"] == active_session["target_id"]), "?")
)
icon = "🤖" if active_session["target_type"] == "chatbot" else "🧩"
st.caption(f"{icon} Chatting with **{target_label}**")

messages = api_get(f"/api/chat/sessions/{active_id}/messages")

for msg in messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    elif msg["role"] == "assistant":
        with st.chat_message("assistant"):
            st.markdown(msg["content"])
            speak_button(msg["content"], key=f"speak_{msg['id']}")
            render_citations(msg.get("citations", []))

st.caption("🎤 Tap to speak your message (Chrome/Edge recommended)")
voice_text = speech_to_text(
    language="en",
    start_prompt="🎤 Speak",
    stop_prompt="⏹️ Stop & send",
    just_once=True,
    use_container_width=False,
    key=f"mic_{active_id}",
)

prompt = st.chat_input("Message Agent Studio...")
if voice_text:
    prompt = voice_text

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = api_post(f"/api/chat/sessions/{active_id}/messages", {"content": prompt})
        st.markdown(response["content"])
        render_citations(response.get("citations", []))
    st.rerun()
