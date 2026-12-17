import ast
import logging
import re
from pathlib import Path

import pandas as pd

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("DeterministicEval")


def calculate_overlap_relevance(chunk: str, ref_clean: str, ref_words: set) -> int:
    """Checks substring match or token overlap (> 0.6) against reference text."""
    chunk_clean = str(chunk).lower().strip()
    if ref_clean and ref_clean in chunk_clean:
        return 1

    chunk_words = set(re.findall(r"\b\w+\b", chunk_clean))
    if not ref_words:
        return 0

    overlap = len(ref_words.intersection(chunk_words)) / len(ref_words)
    return 1 if overlap > 0.6 else 0


def run_deterministic(input_csv: str, output_csv: str):
    in_path = Path(input_csv).resolve()
    logger.info(f"Loading data from: {in_path}")
    if not in_path.exists():
        logger.error(f"File not found: {in_path}")
        return

    df = pd.read_csv(in_path)
    results = []
    k_values = [1, 3, 5]

    logger.info(f"Running deterministic retrieval metrics on {len(df)} samples...")

    for _, row in df.iterrows():
        reference = str(row.get("reference", ""))
        ref_clean = reference.lower().strip()
        ref_words = set(re.findall(r"\b\w+\b", ref_clean))

        raw_ctx = row.get("retrieved_contexts", [])
        if isinstance(raw_ctx, list):
            contexts = raw_ctx
        else:
            try:
                parsed = ast.literal_eval(str(raw_ctx))
                contexts = parsed if isinstance(parsed, list) else [str(parsed)]
            except (ValueError, SyntaxError):
                contexts = [str(raw_ctx)]

        relevance_array = [calculate_overlap_relevance(c, ref_clean, ref_words) for c in contexts]
        total_relevant = sum(relevance_array)
        row_metrics = {}

        for k in k_values:
            top_k = relevance_array[:k]
            row_metrics[f"Precision@{k}"] = sum(top_k) / k
            row_metrics[f"Recall@{k}"] = (
                sum(top_k) / total_relevant if total_relevant > 0 else 0.0
            )

        try:
            row_metrics["MRR"] = 1.0 / (relevance_array.index(1) + 1)
        except ValueError:
            row_metrics["MRR"] = 0.0

        results.append(row_metrics)

    metrics_df = pd.DataFrame(results)
    final_df = pd.concat([df.reset_index(drop=True), metrics_df], axis=1)

    out_path = Path(output_csv).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(out_path, index=False)

    logger.info("=== Deterministic Retrieval Scores Summary ===")
    for col in metrics_df.columns:
        logger.info(f" -> {col:<15}: {metrics_df[col].mean():.4f}")
    logger.info(f"Report saved to: {out_path}")


if __name__ == "__main__":
    run_deterministic(
        str(config.EVAL_DIR / "dataset" / "generated_eval_dataset.csv"),
        str(config.EVAL_DIR / "results" / "deterministic_scored.csv"),
    )