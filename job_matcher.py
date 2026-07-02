from groq import Groq
from dotenv import load_dotenv
import os
load_dotenv()
import json

# Why: We need Groq to intelligently extract structured info from resume
# Manual parsing with regex would break on different resume formats
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def extract_resume_profile(vectorstore):
    """
    What: Pulls all resume chunks from Chroma and asks LLM to extract
    a structured profile — skills, experience level, location, job titles
    
    Why: We need this structured data to build a smart job search query
    Instead of searching "software engineer" we search
    "Python ML engineer fresher Bangalore" — much more targeted
    """
    
    # Step 1: Get ALL chunks from vectorstore
    # Why k=20: we want the full resume context, not just top 2 chunks
    print("\n[job_matcher] Fetching all resume chunks from Chroma...")
    all_chunks = vectorstore.similarity_search("skills experience education projects", k=20)
    
    # Step 2: Combine all chunks into one big context
    # Why: LLM needs the full picture to accurately assess experience level
    full_context = "\n\n".join([chunk.page_content for chunk in all_chunks])
    print(f"[job_matcher] Got {len(all_chunks)} chunks, total {len(full_context)} chars")
    
    # Step 3: Ask LLM to extract structured profile
    # Why JSON: we need to parse the response programmatically
    # We explicitly tell it "only JSON, no extra text" to avoid parsing errors
    print("[job_matcher] Asking LLM to extract resume profile...")
    
    prompt = f"""You are a resume analyzer. Extract key information from this resume and return ONLY a JSON object.

Resume Content:
{full_context}

Extract and return ONLY this JSON (no extra text, no markdown, no backticks):
{{
    "full_name": "candidate's full name",
    "location": "city and country/state",
    "experience_level": "fresher or junior or mid or senior",
    "primary_skills": ["skill1", "skill2", "skill3"],
    "job_titles": ["most suitable job title 1", "most suitable job title 2", "most suitable job title 3"],
    "years_of_experience": "0 or 1 or 2 etc as a number",
    "domain": "main domain like AI/ML or fullstack or data science etc"
}}

Rules:
- experience_level: fresher = 0-1 years, junior = 1-3 years, mid = 3-5 years, senior = 5+ years
- job_titles: suggest realistic titles based on their actual skills and experience
- primary_skills: top 5 most marketable skills only
- Return ONLY the JSON, absolutely nothing else"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1  # low temp = consistent structured output
    )
    
    raw_response = response.choices[0].message.content
    print(f"[job_matcher] Raw LLM response:\n{raw_response}")
    
    # Step 4: Parse JSON response
    # Why try/except: LLM sometimes adds extra text despite instructions
    # We handle that gracefully instead of crashing
    try:
        profile = json.loads(raw_response)
        print(f"\n[job_matcher] Successfully extracted profile:")
        print(f"  Name: {profile.get('full_name')}")
        print(f"  Location: {profile.get('location')}")
        print(f"  Experience Level: {profile.get('experience_level')}")
        print(f"  Primary Skills: {profile.get('primary_skills')}")
        print(f"  Suggested Job Titles: {profile.get('job_titles')}")
        return profile
    except json.JSONDecodeError:
        # If JSON parsing fails, return a safe default
        print("[job_matcher] WARNING: Could not parse LLM response as JSON, using defaults")
        return {
            "full_name": "Candidate",
            "location": "India",
            "experience_level": "fresher",
            "primary_skills": ["Python"],
            "job_titles": ["Software Engineer"],
            "years_of_experience": "0",
            "domain": "Software Engineering"
        }

def build_search_query(profile):
    """
    What: Converts the extracted profile into a targeted job search query
    
    Why: JSearch API works best with specific queries
    "Python" returns 10000 jobs — too broad
    "Python machine learning fresher" returns 200 relevant jobs — much better
    """
    
    # Take top 2 skills + first job title + experience level
    top_skills = " ".join(profile.get("primary_skills", [])[:2])
    job_title = profile.get("job_titles", ["Software Engineer"])[0]
    full_location = profile.get("location", "India")
    city = full_location.split(",")[0].strip()    
    # Build query string
    query = f"{job_title} {top_skills}"
    
    print(f"\n[job_matcher] Built search query: '{query}'")
    print(f"[job_matcher] Location filter: '{city}'")
    
    return query, city

if __name__ == "__main__":
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma
    from job_search import fetch_jobs  # import the API function
    
    print("Loading vectorstore...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings
    )
    
    # Step 1: Extract profile from resume
    profile = extract_resume_profile(vectorstore)
    
    # Step 2: Build search query
    query, location = build_search_query(profile)
    
    # Step 3: Fetch real jobs using the query
    print(f"\n[test] Now fetching real jobs...")
    jobs = fetch_jobs(query=query, location=location, num_results=5)
    
    # Step 4: Print final results
    print(f"\n{'='*50}")
    print(f"FINAL RESULT: {len(jobs)} jobs found for {profile['full_name']}")
    for i, job in enumerate(jobs):
        print(f"\n{i+1}. {job['title']} at {job['company']}")
        print(f"   Location: {job['location']}")
        print(f"   Type: {job['employment_type']}")
        print(f"   Salary: {job['salary']}")
        print(f"   Apply: {job['apply_link']}")