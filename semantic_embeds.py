import os
import sys
import time
import logging
import base64
import dotenv

dotenv.load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
# PyPDFLoader is a python PDF parsing library, structure based parsing and  very fast
from langchain_docling.loader import DoclingLoader
# Doclingloader can load PDF, PPTX using DL based OCR scanning

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

from openai import OpenAI

logging.basicConfig(
    level=logging.INFO,
    format = "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("rag.log"),
    ]
)

logger = logging.getLogger(__name__)

logger.info("Starting the RAG pipeline")

start  = time.perf_counter()
loader = PyPDFLoader("1810.04805.pdf")
documents = loader.load()
logger.info(f"Time taken to load the documents: {(time.perf_counter() - start):.3f} seconds")

logger.info(f"Number of documents loaded: {len(documents)}")

logger.info("Splitting the documents into chunks")
start = time.perf_counter()

text_splitter = RecursiveCharacterTextSplitter(
    # separators=[
    #     "\n\n",
    #     "\n",
    #     " ",
    #     ".",
    # ], 
    # these are the default seperators that will be used to splitt the text you can configure the parameter according to your requirement
    chunk_size = 500,
    chunk_overlap = 75,
    length_function = len,
    is_separator_regex = False,
)
# split_documents method is used to split existing documents into chunks 
# => List[Document] -> List[Document]
chunks  = text_splitter.split_documents(documents)

# The create_documents method is used to create documents from a list of strings
# => List[str] -> List[Document]
# chunks = text_splitter.create_documents([documents])

logger.info(f"Time Taken to Chunk the documents : {(time.perf_counter() - start):.3f} seconds")
logger.info(f"Number of chunks generated: {len(chunks)}")

for i in chunks[:5]:
    logger.info(str(i.page_content))

nvidia_api_key = os.getenv("NVIDIA_API_KEY")
nvidia_model = NVIDIAEmbeddings(
  model="nvidia/nemotron-3.5-embed-8b",
  api_key=nvidia_api_key,
  truncate="END",
)



