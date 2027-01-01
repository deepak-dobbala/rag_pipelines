from langchain_community.document_loaders import PyPDFLoader
# PyPDFLoader is a python PDF parsing library, structure based parsing and  very fast
from langchain_docling.loader import DoclingLoader
# Doclingloader can load PDF, PPTX using DL based OCR scanning

from langchain_text_splitters import RecursiveCharacterTextSplitter



loader = PyPDFLoader("1810.04805.pdf")


documents = loader.load()

print(len(documents))

text_splitter = RecursiveCharacterTextSplitter(
    
)
