from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from datasets import Dataset
from dotenv import load_dotenv
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from rag_pipeline import load_and_chunk_articles, build_vectorstore, build_rag_chain

load_dotenv()

def run_evaluation():
    print("Loading pipeline...")
    chunks = load_and_chunk_articles()
    vectorstore = build_vectorstore(chunks)
    chain = build_rag_chain(vectorstore)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    test_data = [
    {
        "question": "What is happening with earnings season?",
        "ground_truth": "Earnings season is ramping up with companies providing performance insights."
    },
    {
        "question": "Why is the stock market hitting records despite the Iran war?",
        "ground_truth": "The stock market is hitting records despite the Iran war due to investor optimism."
    },
    {
        "question": "What happened with Netflix stock?",
        "ground_truth": "Netflix stock sank after the streamer reiterated guidance."
    },
     ]

    print("Running RAG on test questions...")
    eval_data = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }

    for item in test_data:
        question = item["question"]
        ground_truth = item["ground_truth"]

        answer = chain.invoke(question)
        docs = retriever.invoke(question)
        contexts = [d.page_content for d in docs]

        eval_data["question"].append(question)
        eval_data["answer"].append(answer)
        eval_data["contexts"].append(contexts)
        eval_data["ground_truth"].append(ground_truth)

        print(f"Q: {question}")
        print(f"A: {answer[:100]}...")
        print()

    dataset = Dataset.from_dict(eval_data)

    llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings())

    print("Running RAGAs evaluation...")
    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings
    )

    print("\n=== RAGAs Evaluation Results ===")
    df = results.to_pandas()
    print("Columns:", df.columns.tolist())
    print(f"Faithfulness:      {df['faithfulness'].mean():.3f}")
    print(f"Answer Relevancy:  {df['answer_relevancy'].mean():.3f}")
    print(f"Context Precision: {df['context_precision'].mean():.3f}")

    return results

if __name__ == "__main__":
    run_evaluation()