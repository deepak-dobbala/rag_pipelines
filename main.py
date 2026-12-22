from ast import Continue
import traceback
from fastapi import FastAPI, status
import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
import ollama

import datetime

app = FastAPI()

client = chromadb.PersistentClient(path="embeddings/chroma_db")

ollama_embedding_function = OllamaEmbeddingFunction(
    url = "http://localhost:11434",
    model_name = "nomic-embed-text",
)

collection = client.get_collection(
    name="personal_profile",
    embedding_function=ollama_embedding_function,
)

@app.get("/")
def read_root():
    return {"message": "Hello World"}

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

@app.get("/ask-author")
def ask(author_name: str, question: str):
    results = collection.query(
        query_texts = [question],
        n_results = 5,
        where = {"author":author_name}
    )
    
    context = ""
    for chunk in results["documents"][0]:
        if chunk == '' or chunk == "\n":
            continue
        context += chunk

    system_query = f"""
        use the Provided Context to answer the Question. If you cannot retreive a concrete answer, just say "Context does not contain relevant informaation".
        Context : {context}
        Question : {question}
    """

    response = ollama.chat(
        model = "qwen2.5:0.5b",
        messages= [{"role":"user", "content":system_query}]
    )

    response_text = "".join(response["message"]["content"].split("\n"))

    return {
        "query" : question,
        "answer" : response_text,
        "context_used" : context
    }


@app.post("/upload")
def upload(author_name: str, author_info: str):

    try:
        author_info = author_info.split(".")
        print(f"loaded the {len(author_info)} chunks for the author {author_name}")
        date = str(datetime.datetime.now())
        collection.add(
            ids = [f"{date}-{i}" for i in range(len(author_info))],
            documents = author_info,
            metadatas = [
                {
                    "author":author_name,
                    "index" : i,
                } for i in range(len(author_info))
            ]
        )
    except Exception as e:
        traceback.print_exc()
        return {"status" : 500, "message" : str(e)  }
    return {"status" : 200, "message" : "data uploaded"}

