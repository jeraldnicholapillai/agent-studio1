import streamlit as st
from utils import setup_page, api_get, api_post, api_put, api_delete

setup_page("Chatbot Builder", icon="🤖")

st.markdown(
    "Design a chat assistant: its persona (system prompt), generation "
    "settings, and — optionally — a RAG knowledge base for grounded, "
    "cited answers."
)

configs = api_get("/api/config")
collections = api_get("/api/rag/collections")
chatbots = api_get("/api/chatbots")

config_options = {"None (use active profile)": None}
config_options.update({f"{c['name']} ({c['endpoint']})": c["id"] for c in configs})

collection_options = {"None": None}
collection_options.update({c["name"]: c["id"] for c in collections})


def chatbot_form(existing: dict | None = None):
    key_prefix = f"edit_{existing['id']}" if existing else "new"

    name = st.text_input("Name", value=existing["name"] if existing else "", key=f"{key_prefix}_name")
    description = st.text_area("Description", value=existing["description"] if existing else "", key=f"{key_prefix}_desc")
    system_prompt = st.text_area(
        "System prompt",
        value=existing["system_prompt"] if existing else "You are a helpful assistant.",
        height=150,
        key=f"{key_prefix}_sys",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        temperature = st.slider("Temperature", 0.0, 2.0,
                                 value=existing["temperature"] if existing else 0.7, step=0.1, key=f"{key_prefix}_temp")
    with col2:
        max_tokens = st.number_input("Max tokens", 50, 4000,
                                      value=existing["max_tokens"] if existing else 800, step=50, key=f"{key_prefix}_max")
    with col3:
        top_p = st.slider("Top P", 0.0, 1.0,
                           value=existing["top_p"] if existing else 1.0, step=0.05, key=f"{key_prefix}_topp")

    azure_default = "None (use active profile)"
    if existing and existing.get("azure_config_id"):
        for label, val in config_options.items():
            if val == existing["azure_config_id"]:
                azure_default = label
    azure_choice = st.selectbox("Azure OpenAI profile", list(config_options.keys()),
                                 index=list(config_options.keys()).index(azure_default), key=f"{key_prefix}_azure")

    use_rag = st.checkbox("Enable RAG (ground answers in a document collection)",
                           value=existing["use_rag"] if existing else False, key=f"{key_prefix}_userag")

    rag_default = "None"
    if existing and existing.get("rag_collection_id"):
        for label, val in collection_options.items():
            if val == existing["rag_collection_id"]:
                rag_default = label

    rag_choice = None
    top_k = existing["top_k"] if existing else 4
    if use_rag:
        rag_choice = st.selectbox("Knowledge base", list(collection_options.keys()),
                                   index=list(collection_options.keys()).index(rag_default), key=f"{key_prefix}_rag")
        top_k = st.slider("Number of chunks to retrieve (top K)", 1, 10, value=top_k, key=f"{key_prefix}_topk")

    return {
        "name": name,
        "description": description,
        "system_prompt": system_prompt,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "top_p": float(top_p),
        "use_rag": use_rag,
        "rag_collection_id": collection_options.get(rag_choice) if use_rag else None,
        "top_k": int(top_k),
        "azure_config_id": config_options.get(azure_choice),
    }


# --- Existing chatbots ---------------------------------------------------------
st.subheader("Your chatbots")

if not chatbots:
    st.info("No chatbots yet. Create one below.")
else:
    for bot in chatbots:
        with st.container(border=True):
            cols = st.columns([4, 2, 1])
            with cols[0]:
                st.markdown(f"**{bot['name']}**")
                st.caption(bot["description"] or "No description")
            with cols[1]:
                badges = []
                if bot["use_rag"]:
                    badges.append("📚 RAG enabled")
                badges.append(f"🌡️ temp {bot['temperature']}")
                st.caption(" · ".join(badges))
            with cols[2]:
                if st.button("Delete", key=f"del_bot_{bot['id']}"):
                    api_delete(f"/api/chatbots/{bot['id']}")
                    st.rerun()

            with st.expander("Edit settings"):
                with st.form(key=f"form_edit_{bot['id']}"):
                    data = chatbot_form(bot)
                    if st.form_submit_button("Save changes", type="primary"):
                        if not data["name"]:
                            st.warning("Name is required.")
                        else:
                            api_put(f"/api/chatbots/{bot['id']}", data)
                            st.success("Saved.")
                            st.rerun()

st.divider()

# --- New chatbot -----------------------------------------------------------------
st.subheader("Create a new chatbot")
with st.form("new_chatbot_form"):
    data = chatbot_form()
    if st.form_submit_button("Create chatbot", type="primary"):
        if not data["name"]:
            st.warning("Name is required.")
        else:
            api_post("/api/chatbots", data)
            st.success(f"Chatbot '{data['name']}' created.")
            st.rerun()
