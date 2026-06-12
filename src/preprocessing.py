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

    # 1. Convert hidden HTML entities and common web artifacts
    text = text.replace(r"\xa0", " ").replace("\xa0", " ")
    text = text.replace(r"\xad", "").replace("\xad", "")
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")

    # 2. Strip any residual structural HTML/XML tags
    text = re.sub(r"<[^>]+>", "", text)

    # 3. Compact consecutive whitespace characters down to single spaces/newlines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)

    return text.strip()

def generate_deterministic_id(text_content: str) -> str:
    """
    Generates a permanent 32-character MD5 cryptographic hash from the chunk text.
    Ensures safe database re-runs (idempotency) without introducing duplicates.
    """
    return hashlib.md5(text_content.encode("utf-8")).hexdigest()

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

    # Ensure critical columns are strictly string types and filled
    core_cols = ['topic', 'focus', 'qtype', 'question', 'answer', 'url']
    for col in core_cols:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    # 2. Filter Edge Outliers (Prune low/high limits based on EDA percentiles)
    df['word_count'] = df['answer'].apply(lambda x: len(x.split()))

    # Lower bound: > 2 words | Upper bound: <= 1263 words (99th percentile)
    df_filtered = df[(df['word_count'] > 2) & (df['word_count'] <= 1263)].copy()
    pruned_count = initial_row_count - len(df_filtered)
    print(f"📉 Outlier Pruning Active: Removed {pruned_count} boundary rows.")

    # 3. Clean Text Formats
    print("🧹 Purging hidden web artifacts and text noise...")
    df_filtered['answer'] = df_filtered['answer'].apply(clean_text_formatting)
    df_filtered['question'] = df_filtered['question'].apply(clean_text_formatting)

    # 4. Initialize Paragraph-Safe Recursive Splitter
    # 1600 characters (~400 words) matching your model's 512-token context window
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
        # Split the clean answer text into paragraph fragments
        answer_chunks = text_splitter.split_text(row['answer'])

        for chunk in answer_chunks:
            # Construct the Contextual Anchor Header
            anchor_header = f"Topic: {row['topic']} | Focus: {row['focus']} | Question: {row['question']}\n"
            final_chunk_text = f"{anchor_header}[Context Block]: {chunk}"

            # Create a permanent unique ID based entirely on the text content
            deterministic_id = generate_deterministic_id(final_chunk_text)

            # Package text chunks with their production metadata tracking tags
            processed_chunks.append({
                "chunk_id": deterministic_id,
                "chunk_text": final_chunk_text,
                "topic": row['topic'],
                "focus": row['focus'],
                "qtype": row['qtype'],
                "question": row['question'],
                "url": row['url']
            })

    # 6. Export Production Files
    df_production = pd.DataFrame(processed_chunks)

    # Secure output directory structure
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_production.to_csv(output_path, index=False, encoding='utf-8')

    print("\n" + "="*50)
    print("🎉 PREPROCESSING LAYER MASTERED SUCCESFULLY!")
    print(f"• Input Baseline Rows:  {initial_row_count}")
    print(f"• Output Chunk Points:  {len(df_production)}")
    print(f"• Production Asset Saved: '{output_path}'")
    print("="*50 + "\n")

if __name__ == "__main__":
    # Configure production path entries
    INPUT_FILE = '../data/MedQuAD_csv/all_questions_answers.csv'
    OUTPUT_FILE = "../data/processed/chunked_medical_qna.csv"

    run_preprocessing_pipeline(INPUT_FILE, OUTPUT_FILE)