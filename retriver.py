from langchain_core.documents import Document

# Maps keywords to sections they should force-fetch
KEYWORD_SECTION_MAP = {
    # Original
    "research": "RESEARCH & ACHIEVEMENTS",
    "achievement": "RESEARCH & ACHIEVEMENTS",
    "paper": "RESEARCH & ACHIEVEMENTS",
    "project": "PROJECTS",
    "built": "PROJECTS",

    # Add these new ones
    "internship": "EXPERIENCE",
    "experience": "EXPERIENCE",
    "intern": "EXPERIENCE",
    "worked": "EXPERIENCE",
    "hackathon": "HACKATHONS & COMPETITIONS",
    "competition": "HACKATHONS & COMPETITIONS",
    "kaggle": "HACKATHONS & COMPETITIONS",
    "won": "HACKATHONS & COMPETITIONS",
    "certification": "CERTIFICATIONS",
    "certified": "CERTIFICATIONS",
    "course": "CERTIFICATIONS",
    "cgpa": "EDUCATION",
    "gpa": "EDUCATION",
    "degree": "EDUCATION",
    "university": "EDUCATION",
    "extracurricular": "EXTRACURRICULAR",
    "hobby": "EXTRACURRICULAR",
    "club": "EXTRACURRICULAR",
    "skill": "SKILLS",
    "language": "SKILLS",
    "tool": "SKILLS"
}

def retrieve_chunks(question, vectorstore, k=2):
    # Step 1: Standard similarity search
    results = vectorstore.similarity_search(question, k=k)

    # Step 2: Keyword boosting
    # If question contains a keyword, force-add chunks from that section
    forced_section = None
    for keyword, section in KEYWORD_SECTION_MAP.items():
        if keyword.lower() in question.lower():
            forced_section = section
            break

    if forced_section:
        forced_results = vectorstore.get(where={"section": forced_section})
        if forced_results and forced_results["documents"]:
            for doc, meta in zip(
                forced_results["documents"],
                forced_results["metadatas"]
            ):
                results.append(Document(page_content=doc, metadata=meta))

    return results