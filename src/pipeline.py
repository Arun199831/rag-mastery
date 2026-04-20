import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from logger import logger
from ingest import fetch_articles
from chunk import load_articles, chunk_documents
from embed import build_vectorstore, load_vectorstore
from retrieve import get_retriever
from generate import generate_answer
from dotenv import load_dotenv

load_dotenv()

def run_ingestion():
    logger.info("=== STEP 1: INGESTION ===")
    articles = fetch_articles()
    return articles

def run_chunking():
    logger.info("=== STEP 2: CHUNKING ===")
    docs = load_articles()
    chunks = chunk_documents(docs)
    return chunks

def run_embedding(chunks):
    logger.info("=== STEP 3: EMBEDDING ===")
    vectorstore = build_vectorstore(chunks)
    return vectorstore

def run_pipeline(question: str, reingest: bool = False):
    logger.info(f"Starting RAG pipeline for: '{question}'")
    
    if reingest:
        run_ingestion()
    
    chunks = run_chunking()
    vectorstore = run_embedding(chunks)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    answer = generate_answer(question, retriever)
    
    logger.info("=== PIPELINE COMPLETE ===")
    return answer

if __name__ == "__main__":
    question = "What is happening with oil prices?"
    answer = run_pipeline(question, reingest=False)
    print(f"\nQuestion: {question}")
    print(f"Answer: {answer}")