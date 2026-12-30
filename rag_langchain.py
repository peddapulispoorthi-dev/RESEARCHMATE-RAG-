
# ==========================================
# ResearchMate - Conversational LangChain RAG
# ==========================================

import os

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

from langchain_classic.chains import create_history_aware_retriever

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
# STEP 3: CREATE EMBEDDINGS AND FAISS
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
# STEP 5: INITIALIZE GEMINI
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
# STEP 6: CREATE HISTORY-AWARE RETRIEVER
# ==========================================

def create_conversational_retriever(retriever, llm):

    contextualize_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            Given the conversation history and the latest user question,
            rewrite the latest question as a standalone question.

            Do not answer the question.

            Preserve the original meaning and important context.
            If the question is already standalone, return it unchanged.
            """
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriever,
        contextualize_prompt
    )

    print("History-aware retriever created successfully!")

    return history_aware_retriever


# ==========================================
# STEP 7: CREATE CONVERSATIONAL RAG CHAIN
# ==========================================

def create_conversational_rag_chain(
    history_aware_retriever,
    llm
):

    answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are ResearchMate, an intelligent PDF research assistant.

            Answer using ONLY the retrieved document context.

            Use the conversation history to understand follow-up questions.

            Do not invent facts or use outside knowledge.

            If the answer is not available in the retrieved context,
            clearly state that the information is not available
            in the uploaded document.

            Retrieved context:

            {context}
            """
        ),

        MessagesPlaceholder(variable_name="chat_history"),

        ("human", "{input}")
    ])

    def retrieve_and_answer(inputs):

        documents = history_aware_retriever.invoke({
            "input": inputs["input"],
            "chat_history": inputs["chat_history"]
        })

        context = "\n\n".join(
            document.page_content
            for document in documents
        )

        answer_chain = answer_prompt | llm | StrOutputParser()

        answer = answer_chain.invoke({
            "context": context,
            "chat_history": inputs["chat_history"],
            "input": inputs["input"]
        })

        return {
            "answer": answer,
            "source_documents": documents
        }

    print("Conversational RAG chain created successfully!")

    return retrieve_and_answer


# ==========================================
# STEP 8: CONVERT HISTORY
# ==========================================

def convert_chat_history(messages):

    history = []

    for message in messages:

        if message["role"] == "user":

            history.append(
                HumanMessage(content=message["content"])
            )

        elif message["role"] == "assistant":

            history.append(
                AIMessage(content=message["content"])
            )

    return history


# ==========================================
# STEP 9: TEST CONVERSATIONAL RAG
# ==========================================

if __name__ == "__main__":

    pdf_path = "sample.pdf"

    documents = load_pdf(pdf_path)
    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks)
    retriever = create_retriever(vector_store)

    llm = create_llm()

    history_aware_retriever = create_conversational_retriever(
        retriever, llm
    )

    rag_chain = create_conversational_rag_chain(
        history_aware_retriever, llm
    )

    chat_history = []

    questions = [
        "What is a Process Control Block (PCB)?",
        "What information does it contain?",
        "Why is it important?"
    ]

    for question in questions:

        result = rag_chain({
            "input": question,
            "chat_history": chat_history
        })

        answer = result["answer"]

        print("\nQuestion:", question)
        print("\nAnswer:", answer)

        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))