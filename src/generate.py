import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from logger import logger
from dotenv import load_dotenv

load_dotenv()

PROMPT_TEMPLATE = """
You are a financial news analyst. Answer the question based only on the context below.
If the answer is not in the context, say "I don't have enough information."

Context:
{context}

Question: {question}

Answer:
"""

def format_docs(docs) -> str:
    return "\n\n".join(d.page_content for d in docs)

def build_chain(retriever):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    logger.info("RAG chain built successfully")
    return chain

def generate_answer(question: str, retriever) -> str:
    chain = build_chain(retriever)
    logger.info(f"Generating answer for: '{question[:60]}'")
    answer = chain.invoke(question)
    logger.info(f"Answer: {answer[:150]}...")
    return answer

if __name__ == "__main__":
    from retrieve import get_retriever
    retriever = get_retriever(k=4)
    question = "What is happening with oil prices?"
    answer = generate_answer(question, retriever)
    print(f"\nQuestion: {question}")
    print(f"Answer: {answer}")