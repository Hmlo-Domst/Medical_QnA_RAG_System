import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

import config
from src.generator import strip_think_blocks
from src.orchestrator import MedicalRagOrchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("DataGenerator")


def _run_single_query(orchestrator: MedicalRagOrchestrator, raw_question: str, session_id: str):
    actual_answer = ""
    captured_contexts = []

    for text_chunk, meta_dict in orchestrator.handle_query_stream(raw_question, session_id):
        if text_chunk:
            actual_answer += text_chunk
        if meta_dict and "contexts" in meta_dict:
            captured_contexts = meta_dict["contexts"]

    if not captured_contexts:
        context_str, _ = orchestrator.retriever.search_and_rerank(raw_question)
        captured_contexts = [c.strip() for c in context_str.split("\n---\n") if c.strip()]

    return strip_think_blocks(actual_answer), captured_contexts


def generate_evaluation_dataset(
        source_csv_path: str,
        output_csv_path: str,
        sample_size: int = 5,
        seed: int | None = None,
        sleep_seconds: float = 5.0,
        max_retries: int = 2,
):
    """Samples questions, runs the RAG pipeline, and writes an evaluation dataset CSV."""
    src_path = Path(source_csv_path).resolve()
    logger.info(f"Loading master questions from: {src_path}")

    if not src_path.exists():
        logger.error(f"Source file not found: {src_path}.")
        return

    df = pd.read_csv(src_path)
    if df.empty:
        logger.warning("Source dataset is empty.")
        return

    sample_df = df.sample(n=min(sample_size, len(df)), random_state=seed).copy()
    logger.info(f"Sampled {len(sample_df)} questions (seed={seed}).")

    orchestrator = MedicalRagOrchestrator()
    eval_records = []
    session_id = f"eval_gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    for idx, (_, row) in enumerate(sample_df.iterrows(), start=1):
        raw_question = str(row.get("question", row.get("user_input", ""))).strip()
        expected_reference = str(
            row.get("answer", row.get("reference", row.get("chunk_text", "")))
        ).strip()

        if not raw_question:
            continue

        logger.info(f"Processing Query [{idx}/{len(sample_df)}]: '{raw_question[:60]}'")

        succeeded = False
        for attempt in range(1, max_retries + 2):
            try:
                clean_answer, captured_contexts = _run_single_query(
                    orchestrator, raw_question, session_id
                )
                eval_records.append({
                    "user_input": raw_question,
                    "retrieved_contexts": captured_contexts if captured_contexts else ["No context found"],
                    "response": clean_answer,
                    "reference": expected_reference,
                })
                succeeded = True
                break
            except Exception as exc:
                if attempt <= max_retries:
                    backoff = sleep_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        f"Attempt {attempt} failed on '{raw_question[:50]}' ({exc}); "
                        f"retrying in {backoff:.1f}s..."
                    )
                    time.sleep(backoff)
                else:
                    logger.error(f"Pipeline failed on query '{raw_question}': {exc}")

        if succeeded and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    out_path = Path(output_csv_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    generated_df = pd.DataFrame(eval_records)
    generated_df.to_csv(out_path, index=False)

    logger.info("=== GENERATION COMPLETE ===")
    logger.info(f"Successfully generated {len(generated_df)} records -> {out_path}")


if __name__ == "__main__":
    generate_evaluation_dataset(
        source_csv_path=str(config.DATA_DIR / "chunked_medical_qna.csv"),
        output_csv_path=str(config.EVAL_DIR / "dataset" / "generated_eval_dataset.csv"),
        sample_size=20,
        seed=None,
    )