import streamlit as st
from utils import setup_page, api_get, api_post, api_delete

setup_page("RAG Builder", icon="📚")

st.markdown(
    "Create knowledge bases backed by **ChromaDB**. Upload PDF, DOCX, PPTX, "
    "or TXT files — they'll be chunked and embedded using the active Azure "
    "OpenAI embedding deployment, ready for retrieval-augmented chat."
)

collections = api_get("/api/rag/collections")

# --- Create collection --------------------------------------------------------
with st.expander("➕ Create a new collection", expanded=(len(collections) == 0)):
    with st.form("new_collection_form", clear_on_submit=True):
        name = st.text_input("Collection name")
        description = st.text_area("Description", placeholder="What kind of documents live here?")
        col1, col2 = st.columns(2)
        with col1:
            chunk_size = st.number_input("Chunk size (characters)", min_value=200, max_value=4000, value=1000, step=100)
        with col2:
            chunk_overlap = st.number_input("Chunk overlap (characters)", min_value=0, max_value=1000, value=150, step=50)

        if st.form_submit_button("Create collection", type="primary"):
            if not name:
                st.warning("Please provide a collection name.")
            else:
                api_post("/api/rag/collections", {
                    "name": name, "description": description,
                    "chunk_size": int(chunk_size), "chunk_overlap": int(chunk_overlap),
                })
                st.success(f"Collection '{name}' created.")
                st.rerun()

st.divider()

if not collections:
    st.info("No collections yet. Create one above to get started.")
    st.stop()

# --- Select collection ---------------------------------------------------------
collection_names = {c["name"]: c for c in collections}
selected_name = st.selectbox("Select a collection", list(collection_names.keys()))
collection = collection_names[selected_name]

col1, col2 = st.columns([3, 1])
with col1:
    st.markdown(f"**{collection['name']}**")
    st.caption(collection["description"] or "No description")
    st.caption(
        f"Chunk size: {collection['chunk_size']} · Chunk overlap: {collection['chunk_overlap']} "
        f"· Chroma collection: `{collection['chroma_collection_name']}`"
    )
with col2:
    if st.button("🗑️ Delete collection", type="secondary"):
        api_delete(f"/api/rag/collections/{collection['id']}")
        st.success("Deleted.")
        st.rerun()

# --- Upload documents ------------------------------------------------------------
st.subheader("Upload documents")
uploaded_files = st.file_uploader(
    "Drop PDF, DOCX, PPTX, or TXT files",
    type=["pdf", "docx", "pptx", "txt"],
    accept_multiple_files=True,
)

if uploaded_files and st.button("Process & embed", type="primary"):
    progress = st.progress(0.0, text="Starting...")
    for i, file in enumerate(uploaded_files):
        progress.progress((i) / len(uploaded_files), text=f"Embedding {file.name}...")
        files = {"file": (file.name, file.getvalue(), file.type)}
        api_post(f"/api/rag/collections/{collection['id']}/upload", files=files)
    progress.progress(1.0, text="Done!")
    st.success(f"Processed {len(uploaded_files)} file(s).")
    st.rerun()

# --- Document list ---------------------------------------------------------------
st.subheader("Documents in this collection")
documents = api_get(f"/api/rag/collections/{collection['id']}/documents")

if not documents:
    st.caption("No documents uploaded yet.")
else:
    for doc in documents:
        with st.container(border=True):
            cols = st.columns([4, 2, 2, 1])
            with cols[0]:
                st.write(f"📄 **{doc['filename']}**")
            with cols[1]:
                st.caption(f"Type: {doc['file_type'].upper()}")
            with cols[2]:
                st.caption(f"Chunks: {doc['chunk_count']}")
            with cols[3]:
                if st.button("Remove", key=f"rm_{doc['id']}"):
                    api_delete(f"/api/rag/documents/{doc['id']}")
                    st.rerun()
# --- Browse indexed chunks --------------------------------------------------------
st.divider()
st.subheader("🗂️ Browse indexed chunks")
st.caption("See exactly what's stored in ChromaDB for this collection.")

page_size = 10
page = st.number_input("Page", min_value=1, value=1, step=1, key=f"chunk_page_{collection['id']}")
offset = (page - 1) * page_size

chunk_data = api_get(f"/api/rag/collections/{collection['id']}/chunks?limit={page_size}&offset={offset}")
total_chunks = chunk_data["total"]
chunks = chunk_data["chunks"]

st.caption(f"{total_chunks} chunk(s) indexed total · showing {offset + 1}–{offset + len(chunks)}")

if not chunks:
    st.caption("No chunks indexed yet — upload a document above.")
else:
    for c in chunks:
        meta = c["metadata"]
        with st.container(border=True):
            st.markdown(
                f"**{meta.get('source', 'unknown')}** — page/slide {meta.get('page', '?')} "
                f"&nbsp;·&nbsp; `{c['id']}`"
            )
            st.write(c["text"][:500] + ("…" if len(c["text"]) > 500 else ""))
# --- Test search -------------------------------------------------------------------
st.divider()
st.subheader("🔍 Test retrieval")
query = st.text_input("Search query", placeholder="Ask something covered by your documents...")
top_k = st.slider("Top K results", 1, 10, 4)

if st.button("Search") and query:
    with st.spinner("Searching..."):
        results = api_post(f"/api/rag/collections/{collection['id']}/search", {"query": query, "top_k": top_k})
    if not results:
        st.info("No results found.")
    else:
        for r in results:
            meta = r["metadata"]
            with st.container(border=True):
                st.markdown(f"**{meta.get('source', 'unknown')}** — page/slide {meta.get('page', '?')} "
                             f"· distance: {r['distance']:.4f}")
                st.write(r["text"][:600] + ("…" if len(r["text"]) > 600 else ""))
