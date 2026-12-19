# scripts/generate_dataset.py
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.ingestion.llm_loader import llm as get_llm

def generate_draft_dataset(
    pdf_path: str | Path,
    num_samples: int = 15,
    output_path: str | Path = PROJECT_ROOT / "tests" / "gold_dataset.json",
):
    pdf_path = Path(pdf_path)
    if not pdf_path.is_absolute():
        pdf_path = PROJECT_ROOT / pdf_path
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise ValueError(f"No text chunks were extracted from {pdf_path}")

    sampled_chunks = random.sample(chunks, min(num_samples, len(chunks)))

    llm = get_llm()
    dataset = []

    for i, chunk in enumerate(sampled_chunks):
        prompt = f"""
        Read the following document excerpt and generate ONE specific, realistic user question 
        and its exact, concise ground-truth answer based ONLY on this text.
        
        Return ONLY valid JSON in this exact format:
        {{"question": "...", "ground_truth": "..."}}

        Text:
        {chunk.page_content}
        """
        response = llm.call(prompt)
        raw_text = response.content if hasattr(response, "content") else str(response)
        clean_json = raw_text.strip()
        if clean_json.startswith("```"):
            clean_json = clean_json.removeprefix("```json").removeprefix("```")
            clean_json = clean_json.removesuffix("```").strip()

        try:
            qa_pair = json.loads(clean_json)
        except json.JSONDecodeError as error:
            print(f"[{i+1}/{len(sampled_chunks)}] Skipped malformed JSON: {error}")
            continue

        if not isinstance(qa_pair, dict) or not all(
            isinstance(qa_pair.get(key), str) and qa_pair[key].strip()
            for key in ("question", "ground_truth")
        ):
            print(f"[{i+1}/{len(sampled_chunks)}] Skipped response missing question or ground_truth")
            continue

        qa_pair["source_page"] = chunk.metadata.get("page", 0) + 1
        qa_pair["category"] = "factual"
        dataset.append(qa_pair)
        print(f"[{i+1}/{len(sampled_chunks)}] Generated: {qa_pair['question']}")

    if not dataset:
        raise RuntimeError("The LLM did not generate any valid question-and-answer pairs.")

    output_path = Path(output_path)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
    print(f"Saved {len(dataset)} question-and-answer pairs to {output_path}")

if __name__ == "__main__":
    generate_draft_dataset(PROJECT_ROOT / "data" / "raw_pdfs" / "report.pdf")
