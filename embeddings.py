# Run this only to test locally:
# python embeddings.py --pdf your_resume.pdf

import argparse
import shutil
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

def run_test(pdf_path):
    if not os.path.exists(pdf_path):
        print(f"ERROR: File not found: {pdf_path}")
        return

    if os.path.exists("./chroma_db"):
        shutil.rmtree("./chroma_db")
        print("Cleared old Chroma database")

    print(f"Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    full_text = "\n".join([p.page_content for p in pages])

    sections = {
        "OBJECTIVE": "", "EDUCATION": "", "SKILLS": "",
        "PROJECTS": "", "RESEARCH & ACHIEVEMENTS": ""
    }
    section_order = list(sections.keys())

    for i, section in enumerate(section_order):
        start = full_text.find(section)
        if start == -1:
            continue
        end = len(full_text)
        for next_section in section_order[i+1:]:
            next_pos = full_text.find(next_section)
            if next_pos != -1 and next_pos > start:
                end = next_pos
                break
        sections[section] = full_text[start:end].strip()

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)
    chunks = []
    for section_name, content in sections.items():
        if not content:
            continue
        if len(content) <= 600:
            chunks.append(Document(
                page_content=f"SECTION: {section_name}\n\n{content}",
                metadata={"section": section_name}
            ))
        else:
            sub_chunks = splitter.split_text(content)
            for sub in sub_chunks:
                chunks.append(Document(
                    page_content=f"SECTION: {section_name}\n\n{sub}",
                    metadata={"section": section_name}
                ))

    print(f"Total chunks: {len(chunks)}")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print(f"Stored {vectorstore._collection.count()} chunks")

    print("\n===== RETRIEVAL TEST =====")
    for question in ["What are the skills?", "What projects were built?", "What is the CGPA?"]:
        results = vectorstore.similarity_search(question, k=1)
        print(f"\nQ: {question}")
        print(f"Section: {results[0].metadata['section']}")
        print(f"Preview: {results[0].page_content[:200]}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=str, default="dummy_resume.pdf")
    args = parser.parse_args()
    run_test(args.pdf)