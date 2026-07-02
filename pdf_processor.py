import shutil
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document


import re

def detect_sections(full_text):
    # What this does: scans every line and checks if it looks like
    # a section header — all caps, short (under 40 chars), no punctuation
    # Examples it catches: "EXPERIENCE", "CERTIFICATIONS", "VOLUNTEER WORK"
    
    lines = full_text.split("\n")
    section_headers = []

    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        # A header is: all uppercase, between 3-40 chars, no sentence punctuation
        alpha_chars = [c for c in line if c.isalpha()]
        if (
            len(alpha_chars) >= 3 and                    # has at least 3 letters
            all(c.isupper() for c in alpha_chars) and    # all letters are uppercase
            len(line) <= 40 and                          # not too long
            "." not in line and                          # not a sentence
            "@" not in line                              # not an email
        ):
            section_headers.append((i, line))

    return section_headers

def extract_sections(full_text):
    # Step 1: Auto-detect all section headers
    lines = full_text.split("\n")
    headers = detect_sections(full_text)

    if not headers:
        # Fallback: if no headers detected, treat whole text as one chunk
        return {"FULL RESUME": full_text}

    # Step 2: Extract content between consecutive headers
    sections = {}
    for i, (line_num, header_name) in enumerate(headers):
        # Content starts after this header line
        start_line = line_num + 1
        # Content ends where next header begins
        end_line = headers[i+1][0] if i+1 < len(headers) else len(lines)
        content = "\n".join(lines[start_line:end_line]).strip()
        if content:
            sections[header_name] = content
            print(f"Detected section: '{header_name}' ({len(content)} chars)")

    return sections

def create_chunks(sections):
    # Converts sections dict into Document chunks
    # Short sections stay whole, long ones get split
    chunks = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)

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
    return chunks

def process_pdf(pdf_path, embeddings):
    # Main function — takes a PDF path and embeddings model
    # Returns a ready-to-use Chroma vectorstore
    print(f"Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    # Guard against empty or unreadable PDFs
    full_text = "\n".join([page.page_content for page in pages])
    if not pages or not full_text.strip():
        raise ValueError("PDF appears to be empty or scanned. Please upload a text-based PDF.")

# Guard against non-resume PDFs (no sections detected)
    sections = extract_sections(full_text)
    if len(sections) <= 1:
        raise ValueError("Could not detect resume sections. Make sure headers are in ALL CAPS.")
    print("Detected sections:", list(sections.keys()))
    print("\nFull extracted text preview:\n", full_text[:500])
    chunks = create_chunks(sections)
    print(f"Created {len(chunks)} chunks")

    # Clear old database
    if os.path.exists("./chroma_db"):
        shutil.rmtree("./chroma_db")

    # Store in Chroma
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print(f"Stored {vectorstore._collection.count()} chunks in Chroma")
    return vectorstore