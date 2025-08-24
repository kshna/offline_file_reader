import os, pickle, requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader
import ollama

CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)

def split_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

def embed_chunks(chunks):
    vectorizer = TfidfVectorizer()
    embeddings = vectorizer.fit_transform(chunks)
    return (vectorizer, embeddings)

def process_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    chunks = split_text(text)
    embeddings = embed_chunks(chunks)
    cache_file = os.path.join(CACHE_DIR, os.path.basename(file_path) + ".pkl")
    with open(cache_file, "wb") as f:
        pickle.dump((chunks, embeddings), f)
    return chunks, embeddings

def process_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    chunks = split_text(text)
    embeddings = embed_chunks(chunks)
    cache_file = os.path.join(CACHE_DIR, os.path.basename(file_path) + ".pkl")
    with open(cache_file, "wb") as f:
        pickle.dump((chunks, embeddings), f)
    return chunks, embeddings

def process_url(url):
    resp = requests.get(url, timeout=10)
    if resp.status_code != 200:
        raise ValueError(f"Failed to fetch {url}: {resp.status_code}")
    text = resp.text
    chunks = split_text(text)
    embeddings = embed_chunks(chunks)
    cache_file = os.path.join(CACHE_DIR, url.replace("://","_").replace("/","_") + ".pkl")
    with open(cache_file, "wb") as f:
        pickle.dump((chunks, embeddings), f)
    return chunks, embeddings

def query_files(query, selected_files, top_k=5, model="llama3.2"):
    all_chunks = []
    all_embeddings = []
    all_vectorizers = []

    for fname in selected_files:
        cache_file = os.path.join(CACHE_DIR, fname + ".pkl")
        if not os.path.exists(cache_file):
            continue
        with open(cache_file, "rb") as f:
            chunks, (vectorizer, embeddings) = pickle.load(f)
            all_chunks.extend(chunks)
            all_embeddings.append(embeddings)
            all_vectorizers.append(vectorizer)

    if not all_chunks:
        return "No content available in selected files."

    # Combine embeddings (naive: just use first vectorizer)
    vectorizer = all_vectorizers[0]
    query_emb = vectorizer.transform([query])
    sims = cosine_similarity(query_emb, all_embeddings[0]).flatten()
    top_indices = sims.argsort()[-top_k:][::-1]
    context = "\n\n".join([all_chunks[i] for i in top_indices])

    prompt = f"Answer the question based on the context below. If the answer is not in the context, answer from your own knowledge.\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer in detail:"

    response = ollama.chat(
        model=model,
        messages=[{"role":"user","content":prompt}],
        options={"num_predict":4096}
    )
    return response["message"]["content"]
