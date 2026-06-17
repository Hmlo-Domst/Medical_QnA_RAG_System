import os
import hashlib
import re
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

def clean_text_formatting(text: str) -> str:
    """
    Purges hidden XML/HTML tags, handles web artifacts like non-breaking spaces,
    and compacts bloated whitespace gaps.
    """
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
    """
    Generates a permanent 64-character SHA-256 cryptographic hash from chunk text.
    Ensures secure, collision-free database re-runs (idempotency).
    """
    return hashlib.sha256(text_content.encode("utf-8")).hexdigest()

def run_preprocessing_pipeline(input_path: str, output_path: str):
    """
    Executes the end-to-end data filtration, text sanitization,
    contextual anchoring, and recursive chunking pipeline.
    """
    print(f"Initializing Preprocessing Engine on: {input_path}")

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Source file not found at: {input_path}. Check your directory setup.")

    # 1. Load Data Asset
    df = pd.read_csv(input_path)
    initial_row_count = len(df)

    core_cols = ['topic', 'focus', 'qtype', 'question', 'answer', 'url']
    for col in core_cols:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    # 2. Filter Edge Outliers
    # Issue 9: word_count column is kept localized as an intermediate series calculation
    word_counts = df['answer'].apply(lambda x: len(x.split()))

    # Lower bound: > 2 words | Upper bound: <= 1263 words (99th percentile)
    df_filtered = df[(word_counts > 2) & (word_counts <= 1263)].copy()
    pruned_count = initial_row_count - len(df_filtered)
    print(f"📉 Outlier Pruning Active: Removed {pruned_count} boundary rows.")

    # 3. Clean Text Formats
    print("🧹 Purging hidden web artifacts and text noise...")
    df_filtered['answer'] = df_filtered['answer'].apply(clean_text_formatting)
    df_filtered['question'] = df_filtered['question'].apply(clean_text_formatting)

    # 4. Initialize Paragraph-Safe Recursive Splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1600,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    processed_chunks = []
    print("Slicing texts and anchoring semantic headers...")

    # 5. Execute Chunking Loop
    for _, row in df_filtered.iterrows():
        answer_chunks = text_splitter.split_text(row['answer'])

        for chunk in answer_chunks:
            # Construct the Contextual Anchor Header
            anchor_header = f"Topic: {row['topic']} | Focus: {row['focus']} | Question: {row['question']}\n"
            final_chunk_text = f"{anchor_header}[Context Block]: {chunk}"

            # Create a permanent unique ID using the updated SHA-256 standard
            deterministic_id = generate_deterministic_id(final_chunk_text)

            processed_chunks.append({
                "chunk_id": deterministic_id,
                "chunk_text": final_chunk_text,
                "topic": row['topic'],
                "focus": row['focus'],
                "qtype": row['qtype'],
                "question": row['question'],
                "url": row['url']
            })

    # 6. Export Production Files (word_count column does not leak here)
    df_production = pd.DataFrame(processed_chunks)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_production.to_csv(output_path, index=False, encoding='utf-8')

    print("\n" + "="*50)
    print(f"• Input Baseline Rows:  {initial_row_count}")
    print(f"• Output Chunk Points:  {len(df_production)}")
    print(f"• Production Asset Saved: '{output_path}'")
    print("="*50 + "\n")

if __name__ == "__main__":
    INPUT_FILE = '../data/all_questions_answers.csv'
    OUTPUT_FILE = "../data/chunked_medical_qna.csv"

    run_preprocessing_pipeline(INPUT_FILE, OUTPUT_FILE)