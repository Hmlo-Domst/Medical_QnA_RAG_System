import os
import pandas as pd
import ast
import re
import logging

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("DeterministicEval")

def calculate_overlap_relevance(chunk: str, ref_clean: str, ref_words: set) -> int:
    """Checks if the retrieved chunk contains the medical answer using optimized pre-computed sets."""
    chunk_clean = str(chunk).lower().strip()

    # Direct substring shortcut match (highly efficient)
    if ref_clean in chunk_clean:
        return 1

    # Token overlap fallback
    chunk_words = set(re.findall(r'\b\w+\b', chunk_clean))
    if not ref_words:
        return 0

    overlap = len(ref_words.intersection(chunk_words)) / len(ref_words)
    return 1 if overlap > 0.6 else 0

def run_deterministic(input_csv: str, output_csv: str):
    logger.info(f"Loading data from: {input_csv}")
    if not os.path.exists(input_csv):
        logger.error(f"File not found: {input_csv}")
        return

    df = pd.read_csv(input_csv)
    results = []
    k_values = [1, 3, 5]

    logger.info(f"Running deterministic retrieval metrics on {len(df)} samples...")

    for idx, row in df.iterrows():
        reference = str(row['reference'])

        # Pre-computing reference properties once per row to eliminate inner-loop recalculations
        ref_clean = reference.lower().strip()
        ref_words = set(re.findall(r'\b\w+\b', ref_clean))

        # Safely parse the retrieved contexts from the CSV string
        try:
            contexts = ast.literal_eval(row['retrieved_contexts'])
        except (ValueError, SyntaxError):
            contexts = [str(row['retrieved_contexts'])]

        # Retrieval Metrics Logic using optimized pre-computations
        relevance_array = [calculate_overlap_relevance(c, ref_clean, ref_words) for c in contexts]
        total_relevant = sum(relevance_array)
        row_metrics = {}

        # Compute Precision and Recall across specified thresholds
        for k in k_values:
            top_k = relevance_array[:k]
            # Precision@K: Density of signal in the current window
            row_metrics[f'Precision@{k}'] = sum(top_k) / k if k > 0 else 0.0
            # Recall@K: Fraction of total available context chunks successfully captured
            row_metrics[f'Recall@{k}'] = sum(top_k) / max(1, total_relevant) if total_relevant > 0 else 0.0

        # Mean Reciprocal Rank (MRR)
        try:
            row_metrics['MRR'] = 1.0 / (relevance_array.index(1) + 1)
        except ValueError:
            row_metrics['MRR'] = 0.0

        results.append(row_metrics)

    # Append new retrieval metrics to the original dataframe
    metrics_df = pd.DataFrame(results)
    final_df = pd.concat([df, metrics_df], axis=1)

    # Save the output
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    final_df.to_csv(output_csv, index=False)

    logger.info("=== Deterministic Retrieval Scores Summary ===")
    for col in metrics_df.columns:
        logger.info(f" -> {col:<15}: {metrics_df[col].mean():.4f}")
    logger.info(f"Report saved to: {output_csv}")

if __name__ == "__main__":
    INPUT_FILE = "dataset/generated_eval_dataset.csv"
    OUTPUT_FILE = "results/deterministic_scored.csv"
    run_deterministic(INPUT_FILE, OUTPUT_FILE)