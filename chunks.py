# Run to preview chunks:
# python chunks.py --pdf your_resume.pdf

import argparse
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_chunk_pdf(pdf_path, chunk_size=800, chunk_overlap=150):
    print(f"Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    print(f"Loaded {len(pages)} pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(pages)
    print(f"Created {len(chunks)} chunks")

    print("\n--- CHUNK PREVIEW ---")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\nChunk {i+1}:")
        print(chunk.page_content[:300])
        print("-" * 40)

    return chunks

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=str, default="dummy_resume.pdf")
    args = parser.parse_args()
    load_and_chunk_pdf(args.pdf)