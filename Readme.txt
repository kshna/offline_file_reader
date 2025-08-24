
docker build -t rag_ollama .
docker run -p 8505:8505 -v $(pwd)/cache:/app/cache -v $(pwd)/uploads:/app/uploads rag_ollama

