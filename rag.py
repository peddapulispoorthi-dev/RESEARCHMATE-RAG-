import time
import os

from dotenv import load_dotenv
from google import genai
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ==========================================
# STEP 1: LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

# Read API key from Streamlit Secrets
# when running on Streamlit Community Cloud.

if not api_key:
    try:
        import streamlit as st
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY is missing. "
        "Configure it in .env or Streamlit Secrets."
    )


# ==========================================
# STEP 2: INITIALIZE GEMINI CLIENT
# ==========================================

client = genai.Client(api_key=api_key)


# ==========================================
# STEP 3: LOAD EMBEDDING MODEL
# ==========================================

model = SentenceTransformer("all-MiniLM-L6-v2")


# ==========================================
# STEP 4: GENERATE EMBEDDINGS
# ==========================================

def embed_texts(texts):

    vectors = model.encode(
        texts,
        normalize_embeddings=True
    )

    return vectors


# ==========================================
# STEP 5: BUILD FAISS VECTOR INDEX
# ==========================================

def build_index(chunks):

    vectors = embed_texts(
        [chunk["text"] for chunk in chunks]
    )

    index = faiss.IndexFlatIP(vectors.shape[1])

    index.add(vectors)

    return index


# ==========================================
# STEP 6: SEARCH RELEVANT CHUNKS
# ==========================================

def search(question, index, chunks, k=4):

    q = embed_texts([question])

    scores, ids = index.search(q, min(k, len(chunks)))

    results = []

    for i, score in zip(ids[0], scores[0]):

        if i == -1:
            continue

        results.append(
            (chunks[i], float(score))
        )

    return results


# ==========================================
# STEP 7: GENERATE ANSWER USING GEMINI
# ==========================================

def answer(question, hits):

    context = "\n\n".join(
        f"[Page {chunk['page']}] {chunk['text']}"
        for chunk, score in hits
    )

    prompt = f"""
    Answer the question using only the context below.

    If the answer is not available in the context,
    say: "I could not find this in the document."

    Do not invent information.

    Context:
    {context}

    Question: {question}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


# ==========================================
# STEP 8: LOAD PDF
# ==========================================

def load_pdf(path):

    reader = PdfReader(path)

    pages = []

    for i, page in enumerate(reader.pages):

        text = page.extract_text() or ""

        pages.append({
            "page": i + 1,
            "text": text
        })

    return pages


# ==========================================
# STEP 9: SPLIT PDF INTO CHUNKS
# ==========================================

def chunk_pages(pages, chunk_size=800, overlap=150):

    chunks = []

    for page in pages:

        text = page["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunks.append({
                "page": page["page"],
                "text": text[start:end]
            })

            if end >= len(text):
                break

            start = end - overlap

    return chunks


# ==========================================
# STEP 10: COMMAND-LINE RAG APPLICATION
# ==========================================

if __name__ == "__main__":

    # Load PDF
    pages = load_pdf("sample.pdf")

    # Split PDF into chunks
    chunks = chunk_pages(pages, 500)

    # Build FAISS index
    index = build_index(chunks)

    print("\n================================")
    print("       RESEARCHMATE RAG")
    print("================================")

    print(f"PDF Pages: {len(pages)}")
    print(f"Total Chunks: {len(chunks)}")

    print("\nYour PDF is ready!")
    print("You can now ask questions.")
    print("Type 'quit' to exit.")

    # Interactive question loop
    while True:

        question = input("\nAsk a question: ")

        if question.strip().lower() == "quit":

            print("Thank you for using ResearchMate!")
            break

        if not question.strip():

            print("Please enter a question.")
            continue

        # Retrieve relevant chunks
        start_time = time.time()

        hits = search(
            question,
            index,
            chunks,
            k=12
        )

        print("\n--- Retrieved Context ---")

        for chunk, score in hits:

            print("\nSimilarity:", round(score, 3))
            print("Page:", chunk["page"])
            print("Text:", chunk["text"])

        print("-------------------------")

        print("\nGenerating answer...")

        try:

            response = answer(question, hits)

            print("\nAnswer:")
            print(response)

            elapsed = time.time() - start_time

            print(f"\nAnswered in {elapsed:.1f} seconds")

        except Exception as e:

            print("\nGemini is temporarily unavailable.")
            print("Please try your question again.")

            print("Error:", e)

            continue

        # Display source pages
        source_pages = sorted({
            chunk["page"]
            for chunk, score in hits
        })

        print("\nSource Pages:", source_pages)