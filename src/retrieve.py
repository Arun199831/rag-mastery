import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from logger import logger
from embed import load_vectorstore

def get_retriever(k: int = 4):
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    logger.info(f"Retriever created with k={k}")
    return retriever

def retrieve_docs(question: str, k: int = 4) -> list:
    retriever = get_retriever(k)
    docs = retriever.invoke(question)
    logger.info(f"Retrieved {len(docs)} chunks for question: '{question[:60]}'")
    for i, doc in enumerate(docs):
        logger.info(f"Chunk {i+1}: {doc.page_content[:100]}...")
    return docs

if __name__ == "__main__":
    question = "What is happening with oil prices?"
    docs = retrieve_docs(question)
    logger.info(f"Total chunks retrieved: {len(docs)}")