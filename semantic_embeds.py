from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("1810.04805.pdf")

documents = loader.load()

print(len(documents))


