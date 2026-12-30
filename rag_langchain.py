# ==========================================
# ResearchMate - LangChain RAG Implementation
# ==========================================
from langchain_core.runnables import RunnableLambda

import os

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser


# Load environment variables
load_dotenv()


# ==========================================
# STEP 1: LOAD PDF
# ==========================================

def load_pdf(file_path):

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    print(f"Total pages loaded: {len(documents)}")

    return documents


# ==========================================
# STEP 2: SPLIT PDF INTO CHUNKS
# ==========================================

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total chunks created: {len(chunks)}")

    return chunks
# ==========================================
# STEP 3: CREATE EMBEDDINGS AND FAISS INDEX
# ==========================================

def create_vector_store(chunks):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    print("FAISS vector database created successfully!")

    return vector_store
# ==========================================
# STEP 4: CREATE RETRIEVER
# ==========================================

def create_retriever(vector_store):

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    print("Retriever created successfully!")

    return retriever
# ==========================================
# STEP 5: INITIALIZE GEMINI LLM
# ==========================================

def create_llm():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing!")

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
        temperature=0.2
    )

    print("Gemini LLM initialized successfully!")

    return llm
# ==========================================
# STEP 6: CREATE RAG ANSWER CHAIN
# ==========================================

def create_rag_chain(retriever, llm):

    prompt = ChatPromptTemplate.from_template("""
    You are ResearchMate, an intelligent PDF research assistant.

    Answer the question using ONLY the context provided below.

    If the answer is not available in the context,
    clearly say that the information is not available
    in the uploaded document.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)

    def retrieve_context(inputs):

        documents = retriever.invoke(inputs["question"])

        context = "\n\n".join(
            document.page_content for document in documents
        )

        return {
            "context": context,
            "question": inputs["question"]
        }

    rag_chain = (
        retrieve_context
        | prompt
        | llm
        | StrOutputParser()
    )

    print("LangChain RAG chain created successfully!")

    return rag_chain

# ==========================================
# TEST RETRIEVAL
# ==========================================

if __name__ == "__main__":

    pdf_path = "sample.pdf"

    documents = load_pdf(pdf_path)
    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks)
    retriever = create_retriever(vector_store)

    llm = create_llm()
    rag_chain = create_rag_chain(retriever, llm)

    question = "What is an photosynthesis?"

    answer = rag_chain.invoke({"question": question})

    print("\nQuestion:", question)
    print("\nResearchMate Answer:")
    print(answer)