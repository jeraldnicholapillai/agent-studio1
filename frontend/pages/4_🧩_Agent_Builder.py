import streamlit as st
from utils import setup_page, api_get, api_post, api_put, api_delete

setup_page("Agent Builder", icon="🧩")

st.markdown(
    "Agents wrap a chatbot with **tools** and step-by-step reasoning "
    "(function calling). Build a chatbot first in **Chatbot Builder**, "
    "then assign it tools here."
)

chatbots = api_get("/api/chatbots")
agents = api_get("/api/agents")
available_tools = api_get("/api/tools")

tool_descriptions = {
    "rag_search": "📚 Knowledge base search — searches the chatbot's linked RAG collection",
    "calculator": "🧮 Calculator — evaluates arithmetic expressions",
    "current_datetime": "🕒 Date & time — returns the current date/time",
}

if not chatbots:
    st.warning("Create a chatbot in **Chatbot Builder** first — agents are built on top of a chatbot.")
    st.stop()

chatbot_options = {c["name"]: c["id"] for c in chatbots}


def agent_form(existing: dict | None = None):
    key_prefix = f"edit_{existing['id']}" if existing else "new"

    name = st.text_input("Name", value=existing["name"] if existing else "", key=f"{key_prefix}_name")
    description = st.text_area("Description", value=existing["description"] if existing else "", key=f"{key_prefix}_desc")

    chatbot_default = 0
    if existing:
        for i, (label, val) in enumerate(chatbot_options.items()):
            if val == existing["chatbot_id"]:
                chatbot_default = i
    chatbot_choice = st.selectbox("Underlying chatbot", list(chatbot_options.keys()),
                                   index=chatbot_default, key=f"{key_prefix}_chatbot")

    instructions = st.text_area(
        "Agent instructions",
        value=existing["instructions"] if existing else "",
        placeholder="e.g. Always search the knowledge base before answering questions about policies. "
                     "Use the calculator for any math.",
        height=120,
        key=f"{key_prefix}_instr",
    )

    selected_tools = st.multiselect(
        "Tools",
        options=list(tool_descriptions.keys()),
        default=existing["tools"] if existing else [],
        format_func=lambda t: tool_descriptions.get(t, t),
        key=f"{key_prefix}_tools",
    )

    max_iter = st.slider("Max reasoning steps", 1, 10,
                          value=existing["max_iterations"] if existing else 5, key=f"{key_prefix}_iter")

    return {
        "name": name,
        "description": description,
        "chatbot_id": chatbot_options[chatbot_choice],
        "instructions": instructions,
        "tools": selected_tools,
        "max_iterations": int(max_iter),
    }


# --- Existing agents -------------------------------------------------------------
st.subheader("Your agents")

if not agents:
    st.info("No agents yet. Create one below.")
else:
    chatbot_names = {c["id"]: c["name"] for c in chatbots}
    for agent in agents:
        with st.container(border=True):
            cols = st.columns([4, 2, 1])
            with cols[0]:
                st.markdown(f"**{agent['name']}**")
                st.caption(agent["description"] or "No description")
            with cols[1]:
                st.caption(f"Chatbot: {chatbot_names.get(agent['chatbot_id'], '?')}")
                if agent["tools"]:
                    st.caption("Tools: " + ", ".join(agent["tools"]))
                else:
                    st.caption("Tools: none")
            with cols[2]:
                if st.button("Delete", key=f"del_agent_{agent['id']}"):
                    api_delete(f"/api/agents/{agent['id']}")
                    st.rerun()

            with st.expander("Edit settings"):
                with st.form(key=f"form_edit_agent_{agent['id']}"):
                    data = agent_form(agent)
                    if st.form_submit_button("Save changes", type="primary"):
                        if not data["name"]:
                            st.warning("Name is required.")
                        else:
                            api_put(f"/api/agents/{agent['id']}", data)
                            st.success("Saved.")
                            st.rerun()

st.divider()

# --- New agent ----------------------------------------------------------------------
st.subheader("Create a new agent")
with st.form("new_agent_form"):
    data = agent_form()
    if st.form_submit_button("Create agent", type="primary"):
        if not data["name"]:
            st.warning("Name is required.")
        else:
            api_post("/api/agents", data)
            st.success(f"Agent '{data['name']}' created.")
            st.rerun()

st.divider()
st.caption(
    "💡 The **rag_search** tool uses the knowledge base linked to the "
    "agent's underlying chatbot (configured in Chatbot Builder)."
)
