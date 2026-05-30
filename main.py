from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import  RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

pdf_path='/Nestle_HR_Policy.pdf'
loader=PyPDFLoader(pdf_path)
documents=loader.load()

splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=30
)

chunks = splitter.split_documents(documents)


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.from_documents(
    chunks,
    embeddings
)
query=input("Enter your query: ")

results=db.similarity_search(
    query,
)
print(results[0].page_content)