from dotenv import load_dotenv

load_dotenv()

from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_DIR = Path("./.chroma")

embeddings_hface = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5"
)


urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

docs = [UnstructuredLoader(web_url=url,chunking_strategy="basic",max_characters=1000000).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250,
    chunk_overlap=0
)

doc_splits = text_splitter.split_documents(docs_list)

if not CHROMA_DIR.exists():
    print("Creating embeddings...")

    vector_store = Chroma.from_documents(
        documents=doc_splits,
        collection_name="rag-chroma",
        embedding=embeddings_hface,
        persist_directory=str(CHROMA_DIR),
    )
else:
    print("Using existing Chroma collection.")
    


retriever = Chroma(
    collection_name="rag-chroma",
    embedding_function=embeddings_hface,
    persist_directory="./.chroma",
).as_retriever()

print(retriever.vectorstore._collection.name)




