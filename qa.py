from groq import Groq
from retriver import retrieve_chunks
from dotenv import load_dotenv
import os

load_dotenv()

def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")
    return Groq(api_key=api_key)

def answer_question(question, vectorstore):
    try:
        client = get_groq_client()
    except ValueError as e:
        return str(e), ["Error"]

    results = retrieve_chunks(question, vectorstore)
    context = "\n\n".join([r.page_content for r in results])

    prompt = f"""You are a helpful assistant that answers questions about a person's resume.
Use ONLY the information provided in the context below to answer the question.
If the answer is not in the context, say "I don't have that information in the resume."
Always mention which section of the resume your answer comes from.

Context:
{context}

Question: {question}

Answer:"""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        answer = response.choices[0].message.content
        sources = list(set([r.metadata.get("section", "Unknown") for r in results]))
        return answer, sources

    except Exception as e:
        error_msg = str(e)
        if "rate_limit" in error_msg.lower():
            return "Rate limit reached. Please wait a moment and try again.", ["Error"]
        elif "invalid_api_key" in error_msg.lower() or "authentication" in error_msg.lower():
            return "Invalid API key. Check your GROQ_API_KEY in .env file.", ["Error"]
        else:
            return f"Something went wrong: {error_msg}", ["Error"]