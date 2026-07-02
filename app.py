import streamlit as st
import os
from langchain_huggingface import HuggingFaceEmbeddings
from pdf_processor import process_pdf
from qa import answer_question
from job_matcher import extract_resume_profile, build_search_query
from job_search import fetch_jobs

# --- Page config ---
st.set_page_config(page_title="Resume Q&A Chatbot", page_icon="📄", layout="centered")

st.title("📄 Resume Q&A Chatbot")
st.caption("Upload a resume PDF and ask anything about it")


# --- Load embedding model once and cache it ---
# Why cache_resource: embedding model is ~80MB
# Loading it on every interaction would make the app very slow
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


embeddings = load_embeddings()

# --- Session state setup ---
# Why session_state: Streamlit reruns entire script on every interaction
# session_state persists data across reruns
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "profile" not in st.session_state:
    st.session_state.profile = None
if "jobs" not in st.session_state:
    st.session_state.jobs = []

# --- Sidebar: PDF upload ---
with st.sidebar:
    st.header("Upload Resume")
    uploaded_file = st.file_uploader("Choose a PDF", type="pdf")

    if uploaded_file and not st.session_state.pdf_processed:
        temp_path = "./temp_uploaded.pdf"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            with st.spinner("Processing PDF..."):
                st.session_state.vectorstore = process_pdf(temp_path, embeddings)
                st.session_state.pdf_processed = True
                st.session_state.messages = []
                st.session_state.profile = None
                st.session_state.jobs = []
                os.remove(temp_path)
            st.success("Ready! Ask your questions.")
        except ValueError as e:
            st.error(f"Could not process PDF: {e}")
            os.remove(temp_path)

    if st.session_state.pdf_processed:
        if st.button("Upload New PDF"):
            st.session_state.pdf_processed = False
            st.session_state.vectorstore = None
            st.session_state.messages = []
            st.session_state.profile = None
            st.session_state.jobs = []
            st.rerun()

# --- Main area ---
if not st.session_state.pdf_processed:
    st.info("👈 Upload a resume PDF from the sidebar to get started")
else:
    # Two tabs — Tab 1: Q&A, Tab 2: Job Matches
    # Why tabs: keeps UI clean, two separate features don't interfere
    tab1, tab2 = st.tabs(["💬 Q&A Chat", "💼 Job Matches"])

    # ==================== TAB 1: Q&A CHAT ====================
    with tab1:
        # Show chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.write(message["content"])
                if "sources" in message:
                    st.caption(f"Sources: {', '.join(message['sources'])}")

        # Handle new question
        if question := st.chat_input("Ask something about the resume..."):
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer, sources = answer_question(
                        question, st.session_state.vectorstore
                    )
                st.write(answer)
                st.caption(f"Sources: {', '.join(sources)}")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )

    # ==================== TAB 2: JOB MATCHES ====================
    with tab2:
        st.subheader("🎯 Jobs Matched to This Resume")
        st.caption(
            "Fetches real job listings from LinkedIn, Indeed & Glassdoor via JSearch"
        )

        # Show Find Jobs button
        # Why store in session_state: so jobs don't disappear when user
        # switches between tabs — Streamlit reruns on every interaction
        location_input = st.text_input(
            "📍 Preferred Job Location",
            placeholder="e.g. Bangalore,Chennai,Hyderabad, Remote",
            value="Bangalore",  # default to Bangalore
        )
        experience_input = st.text_input(
            "🎯 Your Experience Level",
            placeholder="e.g. fresher, 1 year, 2 years",
            value="fresher",
        )
        if st.button("🔍 Find Matching Jobs", type="primary"):
            with st.spinner("Analyzing resume and searching jobs..."):

                # Step 1: Extract profile
                st.write("**Step 1:** Extracting profile from resume...")
                profile = extract_resume_profile(st.session_state.vectorstore)
                st.session_state.profile = profile
                st.write("**Step 2:** Profile extracted successfully!")

                # Step 3: Build queries — one per domain detected
                # Why multiple queries: resume may have multiple skill domains
                # Single query misses entire skill areas
                query, _ = build_search_query(profile)
                location = (
                    location_input.strip() if location_input.strip() else "Bangalore"
                )
                experience = (
                    experience_input.strip() if experience_input.strip() else ""
                )

                # Build domain-specific queries from job titles
                queries = []
                for title in profile.get("job_titles", [])[:3]:
                    top_skill = profile.get("primary_skills", ["Python"])[0]
                    q = (
                        f"{title} {top_skill}".replace("Junior", "")
                        .replace("fresher", "")
                        .strip()
                    )
                    queries.append(q)

                # Also add a fullstack query if fullstack is in skills
                skills_text = " ".join(profile.get("primary_skills", [])).lower()
                if (
                    "full stack" in skills_text
                    or "fullstack" in skills_text
                    or "react" in skills_text
                    or "node" in skills_text
                ):
                    queries.append("Full Stack Developer React Node")
                    queries.append("MERN Stack Developer")

                print(f"[app] Running {len(queries)} queries: {queries}")

                all_jobs = []
                for i, q in enumerate(queries):
                    st.write(
                        f"**Searching {i+1}/{len(queries)}:** `{q}` in `{location}`..."
                    )
                    jobs = fetch_jobs(query=q, location=location, num_results=3)
                    all_jobs.extend(jobs)

                # Remove duplicate jobs by apply_link
                # Why: multiple queries can return same job
                seen_links = set()
                unique_jobs = []
                for job in all_jobs:
                    if job["apply_link"] not in seen_links:
                        seen_links.add(job["apply_link"])
                        unique_jobs.append(job)

                # Filter by experience if user specified
                # Why: fresher shouldn't see "5+ years required" jobs
                if experience:
                    # Step 1: Define what counts as a senior role — always reject these
                    REJECT_EXPERIENCE = [
                        "2+",
                        "3+",
                        "4+",
                        "5+",
                        "6+",
                        "7+",
                        "8+",
                        "9+",
                        "2 year",
                        "3 year",
                        "4 year",
                        "5 year",
                        "senior",
                        "manager",
                        "lead",
                        "principal",
                    ]

                    # Step 2: Define what counts as fresher-friendly — always keep these
                    KEEP_KEYWORDS = [
                        "fresher",
                        "intern",
                        "entry level",
                        "0-1",
                        "0-2",
                        "0 year",
                        "graduate",
                        "trainee",
                        "junior",
                        "associate",
                        "1-2",
                        "1-3",
                    ]

                    filtered_jobs = []
                    for job in unique_jobs:
                        exp_req = job.get("experience_required", "").lower()
                        title = job.get("title", "").lower()
                        desc = job.get("description_snippet", "").lower()

                        # Reject if senior role detected in title or experience field
                        is_senior = any(
                            word in exp_req for word in REJECT_EXPERIENCE
                        ) or any(
                            word in title
                            for word in [
                                "senior",
                                "manager",
                                "lead",
                                "principal",
                                "head",
                            ]
                        )

                        # Keep if fresher-friendly keywords found
                        is_fresher_friendly = (
                            exp_req == "not specified"
                            or any(word in exp_req for word in KEEP_KEYWORDS)
                            or any(word in desc for word in KEEP_KEYWORDS)
                        )

                        if is_fresher_friendly and not is_senior:
                            filtered_jobs.append(job)
                        else:
                            print(f"[filter] Rejected: {job['title']} | exp: {exp_req}")
                        print(
                            f"[debug] Title: {job['title']} | exp_req: '{exp_req}' | is_senior check: {any(word in exp_req for word in REJECT_EXPERIENCE)}"
                        )
                    st.write(
                        f"**Filtered:** {len(unique_jobs)} jobs → {len(filtered_jobs)} matching experience level"
                    )
                    # If filter is too aggressive, fall back to unfiltered
                    unique_jobs = (
                        filtered_jobs if len(filtered_jobs) >= 2 else unique_jobs
                    )
                st.session_state.jobs = unique_jobs
                st.write(f"**Done! Found {len(unique_jobs)} matching jobs**")
        # Display profile summary if available
        if st.session_state.profile:
            profile = st.session_state.profile
            st.divider()

            # Profile summary card
            # Why show this: gives user confidence the AI understood their resume
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "Experience Level", profile.get("experience_level", "N/A").title()
                )
            with col2:
                st.metric("Domain", profile.get("domain", "N/A"))
            with col3:
                st.metric("Location", profile.get("location", "N/A").split(",")[0])

            st.write("**Top Skills Detected:**")
            skills = profile.get("primary_skills", [])
            # Display skills as badges using columns
            cols = st.columns(len(skills))
            for i, skill in enumerate(skills):
                cols[i].success(skill)

        # Display job cards
        if st.session_state.jobs:
            st.divider()
            st.write(f"### 📋 {len(st.session_state.jobs)} Matching Jobs")

            for i, job in enumerate(st.session_state.jobs):
                # Each job in an expander — clean and readable
                # Why expander: shows key info upfront, details on click
                with st.expander(
                    f"**{job['title']}** at {job['company']} — {job['location']}"
                ):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Type:** {job['employment_type']}")
                        st.write(f"**Salary:** {job['salary']}")
                        st.write(
                            f"**Experience Required:** {job['experience_required']}"
                        )
                        st.write(f"**Posted:** {job['posted_at']}")
                    with col2:
                        st.link_button("Apply Now →", job["apply_link"])

                    if job["description_snippet"]:
                        st.write("**Description:**")
                        st.write(job["description_snippet"] + "...")

        elif st.session_state.profile and not st.session_state.jobs:
            st.warning(
                "No jobs found for this profile. Try uploading a different resume or check back later."
            )
