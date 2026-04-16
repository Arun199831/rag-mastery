from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from dotenv import load_dotenv
import json

load_dotenv()

def load_and_chunk_articles():
    with open("data/articles.json") as f:
        articles = json.load(f)
    docs = []
    for a in articles:
        docs.append(Document(
            page_content=f"{a['title']}\n\n{a['content']}",
            metadata={"source": a["source"], "url": a["url"], "date": a["published_at"]}
        ))
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(docs)

def build_vectorstore(chunks):
    embeddings = OpenAIEmbeddings()
    return Chroma.from_documents(chunks, embeddings, persist_directory="chroma_db")

def build_rag_chain(vectorstore):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    
    prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the context below.
If the answer is not in the context, say "I don't have enough information."

Context: {context}

Question: {question}
""")
    
    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs)
    
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


if __name__ == "__main__":
    chunks = load_and_chunk_articles()
    print(f"Total chunks: {len(chunks)}")
    vectorstore = build_vectorstore(chunks)
    chain = build_rag_chain(vectorstore)
    
    result = chain.invoke("what does Trump says?")
    print("\nAnswer:", result)