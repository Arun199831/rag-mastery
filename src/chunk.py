import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from logger import logger
import json

def load_articles(path: str = "data/articles.json") -> list[Document]:
    with open(path) as f:
        articles = json.load(f)
    
    docs = []
    for a in articles:
        docs.append(Document(
            page_content=f"{a['title']}\n\n{a['content']}",
            metadata={
                "source": a["source"],
                "url": a["url"],
                "date": a["published_at"]
            }
        ))
    
    logger.info(f"Loaded {len(docs)} articles as documents")
    return docs

def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", "!", "?", ",", " "]
    )
    
    chunks = splitter.split_documents(docs)
    logger.info(f"Created {len(chunks)} chunks from {len(docs)} documents")
    return chunks

if __name__ == "__main__":
    docs = load_articles()
    chunks = chunk_documents(docs)
    logger.info(f"Sample chunk:\n{chunks[0].page_content[:300]}")