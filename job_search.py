import requests
import os
from dotenv import load_dotenv

load_dotenv()

# Why: JSearch API requires these headers on every request
# X-RapidAPI-Host tells RapidAPI which API we're calling
# X-RapidAPI-Key authenticates us
HEADERS = {
    "X-RapidAPI-Key": os.getenv("RAPIDAPI_KEY"),
    "X-RapidAPI-Host": "jsearch.p.rapidapi.com"
}

BASE_URL = "https://jsearch.p.rapidapi.com/search"

def fetch_jobs(query, location, num_results=5):
    """
    What: Hits JSearch API with our search query and returns job listings
    
    Why num_results=5: Free tier has 200 requests/month
    Fetching 5 jobs per search keeps us well within limits
    Enough to show in UI without wasting quota
    """
    
    print(f"\n[jsearch] Searching jobs for query: '{query}'")
    print(f"[jsearch] Location: '{location}'")
    
    # Step 1: Build request parameters
    # Why date_posted=month: fresher jobs posted recently are more relevant
    # Why remote_jobs_only=false: most Indian internships are in-office
    params = {
        "query": f"{query} in {location}",
        "num_pages": "1",          # one page = ~10 results, we filter to 5
        "date_posted": "month",    # jobs posted in last month only
        "remote_jobs_only": "false"
    }
    
    print(f"[jsearch] API params: {params}")
    
    # Step 2: Make the API call with error handling
    # Why try/except: network calls can fail — we handle gracefully
    try:
        print("[jsearch] Hitting JSearch API...")
        response = requests.get(BASE_URL, headers=HEADERS, params=params, timeout=10)
        
        # Print raw status so we know if API call succeeded
        print(f"[jsearch] API response status: {response.status_code}")
        
        # If status is not 200, something went wrong
        if response.status_code != 200:
            print(f"[jsearch] ERROR: API returned {response.status_code}")
            print(f"[jsearch] Response: {response.text[:200]}")
            return []
        
        data = response.json()
        
        # Step 3: Extract job listings from response
        # Why: JSearch returns data inside "data" key
        raw_jobs = data.get("data", [])
        print(f"[jsearch] Raw jobs returned by API: {len(raw_jobs)}")
        
        if not raw_jobs:
            print("[jsearch] No jobs found for this query")
            return []
        
        # Step 4: Clean and structure each job
        # Why: API returns 40+ fields per job — we only need 8
        # Keeping only what we need makes LLM ranking faster and cheaper
        jobs = []
        for i, job in enumerate(raw_jobs[:num_results]):
            cleaned = {
                "title": job.get("job_title", "N/A"),
                "company": job.get("employer_name", "N/A"),
                "location": f"{job.get('job_city') or ''}, {job.get('job_country') or ''}".strip(", "),
                "employment_type": job.get("job_employment_type", "N/A"),
                "salary": extract_salary(job),
                "experience_required": extract_experience(job),
                "description_snippet": job.get("job_description", "")[:300],
                "apply_link": job.get("job_apply_link", "#"),
                "posted_at": job.get("job_posted_at_datetime_utc", "N/A")[:10]
            }
            jobs.append(cleaned)
            
            # Print each job so we can verify quality
            print(f"\n[jsearch] Job {i+1}:")
            print(f"  Title: {cleaned['title']}")
            print(f"  Company: {cleaned['company']}")
            print(f"  Location: {cleaned['location']}")
            print(f"  Type: {cleaned['employment_type']}")
            print(f"  Salary: {cleaned['salary']}")
            print(f"  Posted: {cleaned['posted_at']}")
        
        print(f"\n[jsearch] Successfully fetched {len(jobs)} jobs")
        return jobs
        
    except requests.exceptions.Timeout:
        print("[jsearch] ERROR: Request timed out after 10 seconds")
        return []
    except requests.exceptions.ConnectionError:
        print("[jsearch] ERROR: Connection failed — check internet")
        return []
    except Exception as e:
        print(f"[jsearch] ERROR: Unexpected error: {e}")
        return []

import re

def extract_salary(job):
    # First try the structured salary fields
    min_sal = job.get("job_min_salary")
    max_sal = job.get("job_max_salary")
    currency = job.get("job_salary_currency", "")
    period = job.get("job_salary_period", "")
    
    if min_sal and max_sal:
        return f"{currency} {min_sal}-{max_sal} per {period}"
    
    # If not found, search inside job description text
    # Why: Indian job sites often put salary in description as "8L - 10L"
    description = job.get("job_description", "")
    
    # Look for patterns like "8L - 10L", "₹8-10 LPA", "8,00,000"
    salary_patterns = [
        r'₹[\d,.]+ ?[-–] ?₹?[\d,.]+\s*(?:LPA|L|lakhs?|per year)?',
        r'[\d,.]+ ?[-–] ?[\d,.]+\s*(?:LPA|L|lakhs?)',
        r'INR\s*[\d,.]+ ?[-–] ?[\d,.]+',
    ]
    
    for pattern in salary_patterns:
        match = re.search(pattern, description, re.IGNORECASE)
        if match:
            return match.group(0).strip()
    
    return "Not specified"

def extract_experience(job):
    """
    What: Extracts required experience from job description
    Why: JSearch doesn't have a dedicated experience field
    but job descriptions always mention it
    """
    description = job.get("job_description", "")
    
    # Look for patterns like "2-3 years", "1+ years", "0-1 years"
    exp_patterns = [
        r'\d+\s*[-–]\s*\d+\s*(?:years?|yrs?)',
        r'\d+\+\s*(?:years?|yrs?)',
        r'fresher|fresh graduate|0 years',
    ]
    
    for pattern in exp_patterns:
        match = re.search(pattern, description, re.IGNORECASE)
        if match:
            return match.group(0).strip()
    
    return "Not specified"


if __name__ == "__main__":
    # Test with progressively simpler queries to find what works
    test_queries = [
        ("Data Science Intern Python Machine Learning fresher", "Bangalore, Karnataka"),
        ("Data Science Intern", "Bangalore"),
        ("Machine Learning Engineer", "India"),
        ("Python Developer", "India"),
        ("Data Science Intern", ""),  # no location filter
    ]
    
    for query, location in test_queries:
        print(f"\n{'='*50}")
        print(f"Testing: '{query}' | Location: '{location}'")
        
        params = {
            "query": f"{query} in {location}" if location else query,
            "num_pages": "1",
            "date_posted": "month",
        }
        
        response = requests.get(BASE_URL, headers=HEADERS, params=params, timeout=20)
        data = response.json()
        count = len(data.get("data", []))
        print(f"Results: {count} jobs")
        
        if count > 0:
            print(f"First job: {data['data'][0].get('job_title')} at {data['data'][0].get('employer_name')}")
            break  # stop at first working query