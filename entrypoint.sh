#!/bin/sh

# Start Ollama server in the background
ollama serve &

# Wait for Ollama service to be ready (loop until it responds)
while ! ollama list | grep -q 'NAME'; do
  echo "Waiting for Ollama server to start..."
  sleep 1
done

# Now start your Streamlit app
exec streamlit run app.py --server.address=0.0.0.0 --server.port=8505

