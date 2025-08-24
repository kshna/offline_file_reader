import streamlit as st
import os
from rag_core import process_file, process_pdf, process_url, query_files, CACHE_DIR

st.title("📄 Offline RAG Agent (Ollama + LLaMA3)")

uploaded_file = st.file_uploader("Upload a file", type=["txt", "md", "pdf"])
if uploaded_file:
    file_path = os.path.join("uploads", uploaded_file.name)
    os.makedirs("uploads", exist_ok=True)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())

    if uploaded_file.name.endswith(".pdf"):
        process_pdf(file_path)
    else:
        process_file(file_path)

    st.success(f"Cached {uploaded_file.name}")

url_input = st.text_input("Or enter a URL to fetch and index")
if url_input and st.button("Fetch URL"):
    try:
        process_url(url_input)
        st.success(f"Fetched and cached {url_input}")
    except Exception as e:
        st.error(f"Failed to fetch URL: {e}")

cached_files = [f.replace(".pkl", "") for f in os.listdir(CACHE_DIR) if f.endswith(".pkl")]
selected_files = st.multiselect("Select files to query", cached_files, default=cached_files)

query = st.text_area("Enter your query")
if st.button("Ask"):
    if not query.strip():
        st.warning("Please enter a query")
    else:
        answer = query_files(query, selected_files)
        st.write("### Answer:")
        st.write(answer)
