from fastapi import FastAPI
import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction

app = FastAPI()

client = chromadb.PersistentClient(path="./chroma_db")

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

@app.get("/ask")
def query_collection(query: str):
    results = collection.query(
        query_texts=[query],
        n_results=3,
    )

    content = "\n".join(results["documents"][0])
    