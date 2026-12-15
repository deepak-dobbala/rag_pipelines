from ast import Continue
from fastapi import FastAPI
import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
import ollama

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
        n_results=5,  # Return the top 2 matches
    )
    # Combine the matching chunks into a single string
    # context = "\n".join(results["documents"][0])

    context = ""
    for doc in results["documents"][0]:
        if doc=="\n":
            continue
        doc = doc.split("\n")
        context += "".join(doc)

    # STEP 2 : Augment - aggregate  the context along with the system prompt for the AI model
    system_prompt = f"""
                use the Provided context to answer the query. If you cannot retreive a concrete answer, just say "I don't know".
                Context : {context}
                Question : {question}
            """
    
    # STEP 3 : Generation - pass the system prompt onto the local model running on Ollama which can return a response
    response = ollama.chat(
        model = "qwen2.5:0.5b",
        messages=[{"role":"user", "content": system_prompt}],
    )
    
    return {
        "query" : question,
        "answer" : response["message"]["content"],
        "context_used" : context,
    }