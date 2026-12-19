from datetime import datetime

import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)

ollama_embedding_function  = OllamaEmbeddingFunction(
    url = "http://localhost:11434",
    model_name = "nomic-embed-text",
)   
with open("data/personal_profile.txt", "r") as file:
    lines = []
    for line in file.readlines():
        if line[:2]!="/n":
            lines.append(line)

print(f"loaded {len(lines)} lines from personal_profile.txt")

chroma_client = chromadb.PersistentClient(path="embeddings/chroma_db")

collection = chroma_client.get_or_create_collection(
    name="personal_profile", 
    embedding_function=ollama_embedding_function, 
    metadata={
        "description": "Personal profile of the user",
        "created": str(datetime.now()),
        "chunk_size": len(lines),
    }
)


# Add chunks to the collection - ChromaDB automatically generates embeddings 
collection.add(
    ids=[f"chunk{i}" for i in range(len(lines))],  # Unique ID for each chunk
    documents=lines,  # The actual text content
    metadatas=[{"source": "profile", "chunk_index": i} for i in range(len(lines))],
)

print(f"Added {len(lines)} chunks to the 'personal_profile' collection.")
print("Knowledge base built successfully!")
