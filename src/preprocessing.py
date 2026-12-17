import hashlib
import os
import re
from pathlib import Path

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

OUTPUT_COLUMNS = ["chunk_id", "chunk_text", "topic", "focus", "qtype", "question", "url"]


def clean_text_formatting(text: str) -> str:
    """Removes web artifacts, HTML tags, and redundant whitespace."""
    if not isinstance(text, str):
        return ""

    text = text.replace(r"\xa0", " ").replace("\xa0", " ")
    text = text.replace(r"\xad", "").replace("\xad", "")
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")

    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)

    return text.strip()


def generate_deterministic_id(text_content: str) -> str:
    """Generates a deterministic 64-character SHA-256 ID from chunk text."""
    return hashlib.sha256(text_content.encode("utf-8")).hexdigest()


def run_preprocessing_pipeline(input_path: str, output_path: str):
    """Filters, cleans, chunks, and exports medical Q&A records."""
    print(f"Initializing Preprocessing Engine on: {input_path}")

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Source file not found at: {input_path}.")

    df = pd.read_csv(input_path)
    initial_row_count = len(df)

    core_cols = ["topic", "focus", "qtype", "question", "answer", "url"]
    for col in core_cols:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    word_counts = df["answer"].apply(lambda x: len(x.split()))
    df_filtered = df[(word_counts > 2) & (word_counts <= 1263)].copy()
    pruned_count = initial_row_count - len(df_filtered)
    print(f"Outlier Pruning Active: Removed {pruned_count} boundary rows.")

    print("Purging web artifacts and text noise...")
    df_filtered["answer"] = df_filtered["answer"].apply(clean_text_formatting)
    df_filtered["question"] = df_filtered["question"].apply(clean_text_formatting)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1600,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    processed_chunks = []
    print("Slicing texts and anchoring semantic headers...")

    for _, row in df_filtered.iterrows():
        answer_chunks = text_splitter.split_text(row["answer"])
        for chunk in answer_chunks:
            if not chunk.strip():
                continue
            anchor_header = (
                f"Topic: {row['topic']} | Focus: {row['focus']} | Question: {row['question']}\n"
            )
            final_chunk_text = f"{anchor_header}[Context Block]: {chunk.strip()}"
            processed_chunks.append({
                "chunk_id": generate_deterministic_id(final_chunk_text),
                "chunk_text": final_chunk_text,
                "topic": row["topic"],
                "focus": row["focus"],
                "qtype": row["qtype"],
                "question": row["question"],
                "url": row["url"],
            })

    df_production = pd.DataFrame(processed_chunks, columns=OUTPUT_COLUMNS)
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df_production.to_csv(out_file, index=False, encoding="utf-8")

    print("\n" + "=" * 50)
    print(f"• Input Baseline Rows:  {initial_row_count}")
    print(f"• Output Chunk Points:  {len(df_production)}")
    print(f"• Production Asset Saved: '{out_file}'")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    run_preprocessing_pipeline(
        str(config.DATA_DIR / "all_questions_answers.csv"),
        str(config.DATA_DIR / "chunked_medical_qna.csv"),
    )