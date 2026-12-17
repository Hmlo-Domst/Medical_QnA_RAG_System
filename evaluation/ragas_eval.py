import ast
import logging
import time
from pathlib import Path

import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
from ragas.run_config import RunConfig

import config
from src.generator import strip_think_blocks

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("RagasEval")


def safe_parse(ctx):
    if isinstance(ctx, list):
        return ctx
    try:
        parsed = ast.literal_eval(str(ctx))
        return parsed if isinstance(parsed, list) else [str(parsed)]
    except Exception:
        return [str(ctx)]


def run_ragas_evaluation(input_csv: str, output_csv: str):
    in_path = Path(input_csv).resolve()
    logger.info(f"Loading data from: {in_path}")
    if not in_path.exists():
        logger.error(f"File not found: {in_path}")
        return

    df = pd.read_csv(in_path)
    df["response"] = df["response"].apply(strip_think_blocks)
    df["retrieved_contexts"] = df["retrieved_contexts"].apply(safe_parse)

    logger.info(f"Initializing RAGAS with Judge LLM: {config.JUDGE_LLM}")
    base_llm = ChatGroq(
        model=config.JUDGE_LLM,
        temperature=0.0,
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    base_embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

    judge_llm = LangchainLLMWrapper(base_llm)
    judge_embeddings = LangchainEmbeddingsWrapper(base_embeddings)

    metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
        ContextPrecision(llm=judge_llm),
        ContextRecall(llm=judge_llm),
    ]

    ds = Dataset.from_dict({
        "user_input": df["user_input"].tolist(),
        "response": df["response"].tolist(),
        "retrieved_contexts": df["retrieved_contexts"].tolist(),
        "reference": df["reference"].tolist(),
    })

    results_list = []
    base_delay = 15

    logger.info(f"Starting row-by-row semantic evaluation ({len(ds)} items)...")
    for i in range(len(ds)):
        logger.info(f"Evaluating item [{i + 1}/{len(ds)}]...")

        attempt = 0
        success = False
        row_score_df = None

        while not success and attempt < 3:
            try:
                score = evaluate(
                    ds.select([i]),
                    metrics=metrics,
                    run_config=RunConfig(max_workers=1, max_retries=2),
                )
                row_score_df = score.to_pandas()
                success = True
                time.sleep(base_delay)
            except Exception as exc:
                attempt += 1
                wait_time = base_delay * (2 ** attempt)
                logger.warning(
                    f"Glitch/rate limit on row {i + 1} (Attempt {attempt}/3). "
                    f"Backing off {wait_time}s: {exc}"
                )
                time.sleep(wait_time)

        if success and row_score_df is not None:
            results_list.append(row_score_df)
        else:
            logger.error(f"Permanent evaluation failure on row {i + 1}.")
            results_list.append(pd.DataFrame([{m.name: None for m in metrics}]))

    full_results = pd.concat(results_list, ignore_index=True)
    for col in full_results.columns:
        if col not in df.columns:
            df[col] = full_results[col]

    out_path = Path(output_csv).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    logger.info("=== RAGAS Semantic Scores Summary ===")
    for m in metrics:
        if m.name in df.columns:
            logger.info(f" -> {m.name:<18}: {df[m.name].mean():.4f}")
    logger.info(f"Report saved to: {out_path}")


if __name__ == "__main__":
    run_ragas_evaluation(
        str(config.EVAL_DIR / "dataset" / "generated_eval_dataset.csv"),
        str(config.EVAL_DIR / "results" / "ragas_scored.csv"),
    )