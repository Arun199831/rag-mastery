import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from logger import logger
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = "chroma_db"

def build_vectorstore(chunks: list[Document]):
    logger.info(f"Building vectorstore with {len(chunks)} chunks...")
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    logger.info(f"Vectorstore built and saved to {CHROMA_DIR}")
    return vectorstore

def load_vectorstore():
    logger.info(f"Loading existing vectorstore from {CHROMA_DIR}")
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )
    logger.info("Vectorstore loaded successfully")
    return vectorstore

if __name__ == "__main__":
    from chunk import load_articles, chunk_documents
    docs = load_articles()
    chunks = chunk_documents(docs)
    vectorstore = build_vectorstore(chunks)
    logger.info("Embed step complete")