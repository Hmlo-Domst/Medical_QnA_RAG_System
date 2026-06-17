import os
import time
import logging
import pandas as pd
from datetime import datetime
from src.orchestrator import MedicalRagOrchestrator

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("DataGenerator")

def generate_evaluation_dataset(source_csv_path: str, output_csv_path: str, sample_size: int = 5, seed: int = None):
    """
    Simulates user queries against the Medical RAG pipeline and logs the results.
    """
    logger.info(f"Loading master questions from: {source_csv_path}")

    if not os.path.exists(source_csv_path):
        logger.error(f"Source file not found: {source_csv_path}. Please check your path.")
        return

    # Load your raw dataset
    df = pd.read_csv(source_csv_path)

    # Dynamic or reproducible sampling based on seed configuration
    sample_df = df.sample(n=min(sample_size, len(df)), random_state=seed).copy()
    logger.info(f"Sampled {len(sample_df)} questions for generation (Random Seed: {seed}).")

    # Initialize your RAG Pipeline
    orchestrator = MedicalRagOrchestrator()
    eval_records = []

    # Create a unique session ID for the pipeline run
    session_id = f"eval_gen_{datetime.now().strftime('%H%M%S')}"

    logger.info("Starting live pipeline data generation...")

    for idx, row in sample_df.iterrows():
        raw_question = str(row.get('question', row.get('user_input', ''))).strip()
        expected_context = str(row.get('chunk_text', row.get('answer', row.get('reference', '')))).strip()

        logger.info(f"Processing Query [{len(eval_records) + 1}/{len(sample_df)}]")

        actual_answer = ""
        captured_contexts = []

        try:
            # 1. Stream the answer and capture telemetry metadata inline
            for text_chunk, meta_dict in orchestrator.handle_query_stream(raw_question, session_id):
                if text_chunk:
                    actual_answer += text_chunk

                # Intercept context chunks if exposed by the orchestrator metadata
                if meta_dict and "contexts" in meta_dict:
                    captured_contexts = meta_dict["contexts"]

            # 2. Fallback Hook: Only hit the database again if the orchestrator didn't yield context chunks
            if not captured_contexts:
                context_str, _ = orchestrator.retriever.search_and_rerank(raw_question)
                captured_contexts = [chunk.strip() for chunk in context_str.split("\n---\n") if chunk.strip()]

            # 3. Compile the unified evaluation record
            eval_records.append({
                "user_input": raw_question,
                "retrieved_contexts": captured_contexts if captured_contexts else ["No context found"],
                "response": actual_answer.strip(),
                "reference": expected_context
            })

        except Exception as e:
            logger.error(f"Pipeline crashed on query '{raw_question}': {str(e)}")
            continue

        # Steady pacing interval between pipeline generations to respect downstream API thresholds
        time.sleep(5)

    # Save the generated dataset
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    generated_df = pd.DataFrame(eval_records)
    generated_df.to_csv(output_csv_path, index=False)

    logger.info("=== GENERATION COMPLETE ===")
    logger.info(f"Successfully generated {len(generated_df)} records.")
    logger.info(f"File saved ready for evaluation: {output_csv_path}")

if __name__ == "__main__":
    SOURCE_DATA = "../data/chunked_medical_qna.csv"
    OUTPUT_FILE = "dataset/generated_eval_dataset.csv"

    # Set SAMPLES_TO_GENERATE to 5 for quick testing, scale up as needed.
    # Leave seed=None for true randomized sampling across runs.
    generate_evaluation_dataset(
        source_csv_path=SOURCE_DATA,
        output_csv_path=OUTPUT_FILE,
        sample_size=20,
        seed=None
    )