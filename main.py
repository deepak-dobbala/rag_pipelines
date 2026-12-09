from fastapi import FastAPI
import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction

app = FastAPI()

client = chromadb.PersistentClient(path="embeddings/chroma_db")

ollama_embedding_function = OllamaEmbeddingFunction(
    url = "http://localhost:11434",
    model_name = "nomic-embed-text",
)

collection = client.get_or_create_collection(
    name="personal_profile",
    embedding_function=ollama_embedding_function,
)

@app.get("/")
def read_root():
    return {"message": "Hello World"}

@app.get("/items")
def read_item():
    return [{"item_id": 0, "item": "Foo"},
            {"item_id": 1, "item": "Bar"},
            {"item_id": 2, "item": "Baz"}]

@app.get("/items/{item_id}")
def read_item(item_id: int):
    return {"item_id": item_id}

@app.get("/ask")  # This creates a GET endpoint at /ask
def ask(question: str):  # FastAPI automatically reads "question" from the URL query string
    # Step 1: RETRIEVE - search ChromaDB for the 2 most relevant chunks
    results = collection.query(
        query_texts=[question],  # ChromaDB converts this to a vector and finds similar chunks
        n_results=2,  # Return the top 2 matches
    )
    # Combine the matching chunks into a single string
    context = "\n".join(results["documents"][0])
    return {"context": context}
    