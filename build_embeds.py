import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)

ollama_embedding_function  = OllamaEmbeddingFunction(
    url = "http://localhost:11434",
    model = "nomic-embed-text",
)   
with open("data/personal_profile.txt", "r") as file:
    lines = file.readlines()

print(f"loaded {len(lines)} lines from personal_profile.txt")

chroma_client = chromadb.Persistent_Client(path="embeddings/chroma_db")

collection = chroma_client.get_or_create_collection(name="personal_profile", embedding_function=ollama_embedding_function)

