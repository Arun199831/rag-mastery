import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from datasets import Dataset
from logger import logger
from dotenv import load_dotenv
from chunk import load_articles, chunk_documents
from embed import build_vectorstore
from retrieve import get_retriever
from generate import generate_answer, build_chain

load_dotenv()

def generate_test_data(retriever) -> list[dict]:
    import json
    with open("data/articles.json") as f:
        articles = json.load(f)

    test_data = []
    for article in articles[:5]:
        title = article["title"]
        content = article["content"]
        question = f"What is happening with {title.split(':')[0].strip()}?"
        ground_truth = content.split(".")[0] + "."
        test_data.append({
            "question": question,
            "ground_truth": ground_truth
        })

    logger.info(f"Generated {len(test_data)} test cases")
    return test_data

def run_evaluation():
    logger.info("=== STARTING RAGAS EVALUATION ===")

    docs = load_articles()
    chunks = chunk_documents(docs)
    vectorstore = build_vectorstore(chunks)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    chain = build_chain(retriever)

    test_data = generate_test_data(retriever)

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
        docs_retrieved = retriever.invoke(question)
        contexts = [d.page_content for d in docs_retrieved]

        eval_data["question"].append(question)
        eval_data["answer"].append(answer)
        eval_data["contexts"].append(contexts)
        eval_data["ground_truth"].append(ground_truth)

        logger.info(f"Q: {question}")
        logger.info(f"A: {answer[:100]}...")

    dataset = Dataset.from_dict(eval_data)

    llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings())

    logger.info("Running RAGAs metrics...")
    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings
    )

    df = results.to_pandas()
    logger.info("=== RAGAS EVALUATION RESULTS ===")
    logger.info(f"Faithfulness:      {df['faithfulness'].mean():.3f}")
    logger.info(f"Answer Relevancy:  {df['answer_relevancy'].mean():.3f}")
    logger.info(f"Context Precision: {df['context_precision'].mean():.3f}")

    print("\n=== RAGAs Evaluation Results ===")
    print(f"Faithfulness:      {df['faithfulness'].mean():.3f}")
    print(f"Answer Relevancy:  {df['answer_relevancy'].mean():.3f}")
    print(f"Context Precision: {df['context_precision'].mean():.3f}")

    return results

if __name__ == "__main__":
    run_evaluation()