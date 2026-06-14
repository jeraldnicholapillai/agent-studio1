import streamlit as st
from utils import setup_page, api_get, api_post, api_put, api_delete

setup_page("Azure Configuration", icon="⚙️")

st.markdown(
    "Manage one or more Azure OpenAI connection profiles. The **active** "
    "profile is used by all Chatbots, Agents, and the RAG Builder for both "
    "chat completions and embeddings."
)

configs = api_get("/api/config")

# --- Existing configurations -------------------------------------------------
st.subheader("Connection profiles")

if not configs:
    st.info("No Azure OpenAI configurations yet. Add one below.")
else:
    for cfg in configs:
        with st.container(border=True):
            cols = st.columns([3, 3, 2, 2, 2])
            with cols[0]:
                label = f"**{cfg['name']}**"
                if cfg["is_active"]:
                    label += "  🟢 *active*"
                st.markdown(label)
                st.caption(cfg["endpoint"])
            with cols[1]:
                st.caption("Chat deployment")
                st.write(cfg["chat_deployment"] or "—")
                st.caption("Embedding deployment")
                st.write(cfg["embedding_deployment"] or "—")
            with cols[2]:
                if not cfg["is_active"]:
                    if st.button("Activate", key=f"activate_{cfg['id']}"):
                        api_post(f"/api/config/{cfg['id']}/activate")
                        st.rerun()
            with cols[3]:
                if st.button("Test connection", key=f"test_{cfg['id']}"):
                    with st.spinner("Testing..."):
                        result = api_post(f"/api/config/{cfg['id']}/test")
                    st.write(result)
            with cols[4]:
                if st.button("Delete", key=f"delete_{cfg['id']}", type="secondary"):
                    api_delete(f"/api/config/{cfg['id']}")
                    st.rerun()

            with st.expander("Edit"):
                with st.form(key=f"edit_form_{cfg['id']}"):
                    name = st.text_input("Profile name", value=cfg["name"], key=f"name_{cfg['id']}")
                    endpoint = st.text_input("Azure OpenAI endpoint", value=cfg["endpoint"], key=f"ep_{cfg['id']}",
                                              help="e.g. https://my-resource.openai.azure.com")
                    api_key = st.text_input("API key", value=cfg["api_key"], type="password", key=f"key_{cfg['id']}")
                    api_version = st.text_input("API version", value=cfg["api_version"], key=f"ver_{cfg['id']}")
                    chat_dep = st.text_input("Chat deployment name", value=cfg["chat_deployment"], key=f"chat_{cfg['id']}")
                    embed_dep = st.text_input("Embedding deployment name", value=cfg["embedding_deployment"], key=f"embed_{cfg['id']}")
                    if st.form_submit_button("Save changes"):
                        api_put(f"/api/config/{cfg['id']}", {
                            "name": name, "endpoint": endpoint, "api_key": api_key,
                            "api_version": api_version, "chat_deployment": chat_dep,
                            "embedding_deployment": embed_dep,
                        })
                        st.success("Saved.")
                        st.rerun()

st.divider()

# --- Add new configuration ----------------------------------------------------
st.subheader("Add a new connection profile")

with st.form("new_config_form", clear_on_submit=True):
    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("Profile name", value="Default")
        endpoint = st.text_input(
            "Azure OpenAI endpoint",
            placeholder="https://my-resource.openai.azure.com",
        )
        api_key = st.text_input("API key", type="password")
    with col2:
        api_version = st.text_input("API version", value="2024-06-01")
        chat_deployment = st.text_input("Chat model deployment name", placeholder="gpt-4o")
        embedding_deployment = st.text_input("Embedding model deployment name", placeholder="text-embedding-3-small")

    submitted = st.form_submit_button("Add profile", type="primary")
    if submitted:
        if not endpoint or not api_key:
            st.warning("Endpoint and API key are required.")
        else:
            api_post("/api/config", {
                "name": name or "Default",
                "endpoint": endpoint,
                "api_key": api_key,
                "api_version": api_version or "2024-06-01",
                "chat_deployment": chat_deployment,
                "embedding_deployment": embedding_deployment,
            })
            st.success("Profile added.")
            st.rerun()

st.divider()
st.caption(
    "💡 Tip: deployment names are the names you gave your models when "
    "deploying them in Azure AI Studio / Azure OpenAI Studio — they may "
    "differ from the underlying model name (e.g. a `gpt-4o` model deployed "
    "as `my-gpt4o`)."
)
