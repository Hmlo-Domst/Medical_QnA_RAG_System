import os
import pandas as pd
import ast
import re
import time
import logging
from ragas import evaluate
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
from datasets import Dataset
from ragas.run_config import RunConfig
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
import config

load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("RagasEval")

def clean_response(text: str) -> str:
    """Optimized cleanup: only runs full regex if thinking blocks are present."""
    if not isinstance(text, str):
        return ""
    if "<think>" in text:
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        return text.replace('<think>', '').replace('</think>', '').strip()
    return text.strip()

def safe_parse(ctx):
    if isinstance(ctx, list): return ctx
    try: return ast.literal_eval(ctx)
    except: return [str(ctx)]

def run_ragas_evaluation(input_csv: str, output_csv: str):
    logger.info(f"Loading data from: {input_csv}")
    if not os.path.exists(input_csv):
        logger.error(f"File not found: {input_csv}")
        return

    df = pd.read_csv(input_csv)

    # 1. Standardize Data Payloads
    df['response'] = df['response'].apply(clean_response)
    df['retrieved_contexts'] = df['retrieved_contexts'].apply(safe_parse)

    # 2. Setup Wrapped Judge Infrastructure
    logger.info(f"Initializing RAGAS with Wrapped Judge LLM: {config.JUDGE_LLM}")
    base_llm = ChatGroq(
        model=config.JUDGE_LLM,
        temperature=0.0,
        model_kwargs={"response_format": {"type": "json_object"}}
    )
    base_embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

    # Wrap for Ragas v0.2+ compliance
    judge_llm = LangchainLLMWrapper(base_llm)
    judge_embeddings = LangchainEmbeddingsWrapper(base_embeddings)

    metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
        ContextPrecision(llm=judge_llm),
        ContextRecall(llm=judge_llm)
    ]

    # 3. Create Dataset
    ds = Dataset.from_dict({
        "user_input": df["user_input"].tolist(),
        "response": df["response"].tolist(),
        "retrieved_contexts": df["retrieved_contexts"].tolist(),
        "reference": df["reference"].tolist(),
    })

    results_list = []

    # 4. Adaptive Backoff Execution Loop
    logger.info(f"Starting row-by-row semantic evaluation ({len(ds)} items)...")
    for i in range(len(ds)):
        logger.info(f"Evaluating item [{i+1}/{len(ds)}]...")

        attempt = 0
        base_delay = 15
        success = False
        row_score_df = None

        while not success and attempt < 3:
            try:
                score = evaluate(
                    ds.select([i]),
                    metrics=metrics,
                    run_config=RunConfig(max_workers=1, max_retries=2)
                )
                row_score_df = score.to_pandas()
                success = True

                # Adaptive cooldown breathing room between normal hits
                time.sleep(base_delay)

            except Exception as e:
                attempt += 1
                wait_time = base_delay * (2 ** attempt)
                logger.warning(f"Rate limit or API glitch on row {i+1} (Attempt {attempt}/3). Backing off for {wait_time}s. Error: {e}")
                time.sleep(wait_time)

        if success and row_score_df is not None:
            results_list.append(row_score_df)
        else:
            logger.error(f"Permanent evaluation blackout on row {i+1} after maximum retries.")
            results_list.append(pd.DataFrame([{m.name: None for m in metrics}]))

    # 5. Merge and Save
    full_results = pd.concat(results_list, ignore_index=True)
    for col in full_results.columns:
        if col not in df.columns:
            df[col] = full_results[col]

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df.to_csv(output_csv, index=False)

    logger.info("=== RAGAS Semantic Scores Summary ===")
    for m in metrics:
        if m.name in df.columns:
            logger.info(f" -> {m.name:<18}: {df[m.name].mean():.4f}")
    logger.info(f"Report saved to: {output_csv}")

if __name__ == "__main__":
    INPUT_FILE = "dataset/generated_eval_dataset.csv"
    OUTPUT_FILE = "results/ragas_scored.csv"
    run_ragas_evaluation(INPUT_FILE, OUTPUT_FILE)