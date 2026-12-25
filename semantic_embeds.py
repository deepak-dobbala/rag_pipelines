from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharactertextSplitter

loader = PyPDFLoader(1810.04805.pdf)

documents = loader.load()

print(len(documents))