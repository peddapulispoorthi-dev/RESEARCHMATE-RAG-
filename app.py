
import streamlit as st
import hashlib
import uuid
import os

from rag_langchain import (
    load_pdf,
    split_documents,
    create_vector_store,
    create_retriever,
    create_llm,
    create_rag_chain,
)

from database import (
    create_tables,
    save_conversation,
    save_message,
    get_conversations,
    get_messages,
    delete_conversation,
)

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="ResearchMate | AI PDF Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- LIGHT THEME ----------------

st.markdown("""
<style>
.stApp {
    background: #f7f9fc;
    color: #253047;
}

[data-testid="stHeader"] {
    background: #f7f9fc;
}

[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e5eaf2;
}

.main-title {
    font-size: 36px;
    font-weight: 750;
    color: #172554;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
    margin-bottom: 24px;
}

[data-testid="stChatMessage"] {
    background: #ffffff;
    border: 1px solid #e5eaf2;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stMetric"] {
    background: #ffffff;
    padding: 14px;
    border: 1px solid #e5eaf2;
    border-radius: 12px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    border-radius: 10px;
    font-weight: 600;
}

hr {
    border-color: #e5eaf2;
}
</style>
""", unsafe_allow_html=True)


# ---------------- DATABASE AND DOCUMENT FOLDER ----------------

create_tables()

DOCUMENT_FOLDER = "documents"
os.makedirs(DOCUMENT_FOLDER, exist_ok=True)


# ---------------- LOAD SAVED CONVERSATIONS ----------------

if "chats" not in st.session_state:

    st.session_state.chats = {}

    saved_conversations = get_conversations()

    for chat_id, title, pdf_name, pdf_path in saved_conversations:

        saved_messages = get_messages(chat_id)

        messages = []

        for role, content, sources in saved_messages:

            source_pages = []

            if sources:
                try:
                    source_pages = [
                        int(page)
                        for page in sources.split(",")
                        if page.strip()
                    ]
                except ValueError:
                    source_pages = []

            messages.append({
                "role": role,
                "content": content,
                "sources": source_pages,
            })

        st.session_state.chats[chat_id] = {
            "title": title,
            "messages": messages,
            "pdf_name": pdf_name,
            "pdf_path": pdf_path,
            "pdf_hash": None,
            "pages": None,
            "chunks": None,
            "vector_store": None,
        "retriever": None,
        "rag_chain": None,
        }


# ---------------- CREATE NEW CHAT ----------------

def create_chat():

    chat_id = str(uuid.uuid4())

    st.session_state.chats[chat_id] = {
        "title": "New chat",
        "messages": [],
        "pdf_name": None,
        "pdf_path": None,
        "pdf_hash": None,
        "pages": None,
        "chunks": None,
        "vector_store": None,
        "retriever": None,
        "rag_chain": None,
    }

    st.session_state.active_chat_id = chat_id

    save_conversation(
        chat_id,
        "New chat",
        None,
        None,
    )


# ---------------- ACTIVE CHAT ----------------

if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = None

if (
    st.session_state.active_chat_id is None
    or st.session_state.active_chat_id not in st.session_state.chats
):

    if st.session_state.chats:

        st.session_state.active_chat_id = next(
            iter(st.session_state.chats)
        )

    else:

        create_chat()


active_id = st.session_state.active_chat_id
chat = st.session_state.chats[active_id]


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🧠📄 ResearchMate")
    st.caption("Your AI research workspace")

    if st.button("＋ New Chat", use_container_width=True):

        create_chat()
        st.rerun()

    st.divider()

    st.markdown("### Your Conversations")

    chat_items = list(st.session_state.chats.items())
    chat_items.reverse()

    for chat_id, conversation in chat_items:

        col1, col2 = st.columns([5, 1])

        with col1:

            title = conversation["title"]

            if chat_id == st.session_state.active_chat_id:
                title = "● " + title

            if st.button(
                title,
                key=f"open_{chat_id}",
                use_container_width=True,
            ):

                st.session_state.active_chat_id = chat_id
                st.rerun()

        with col2:

            if st.button(
                "✕",
                key=f"delete_{chat_id}",
                help="Delete conversation",
            ):

                # Delete the PDF belonging to this conversation
                pdf_path = conversation.get("pdf_path")

                if pdf_path and os.path.exists(pdf_path):
                    os.remove(pdf_path)

                delete_conversation(chat_id)

                del st.session_state.chats[chat_id]

                if chat_id == st.session_state.active_chat_id:

                    st.session_state.active_chat_id = None

                    if st.session_state.chats:
                        st.session_state.active_chat_id = next(
                            iter(st.session_state.chats)
                        )
                    else:
                        create_chat()

                st.rerun()

    st.divider()

    st.caption("Conversations are saved in SQLite.")
    st.caption("Uploaded PDFs are saved on your computer.")


# ---------------- REFRESH ACTIVE CHAT ----------------

active_id = st.session_state.active_chat_id
chat = st.session_state.chats[active_id]
st.sidebar.write("DEBUG CHAT:", active_id)
st.sidebar.write("DEBUG MESSAGE COUNT:", len(chat["messages"]))

# ---------------- RESTORE SAVED PDF ----------------

if (
    chat["pdf_path"]
    and os.path.exists(chat["pdf_path"])
    and chat["vector_store"] is None
):
    try:
        with st.spinner("Restoring your saved PDF with LangChain..."):
            documents = load_pdf(chat["pdf_path"])
            chunks = split_documents(documents)

            if not chunks:
                st.error("No readable text found in the saved PDF.")
            else:
                vector_store = create_vector_store(chunks)
                retriever = create_retriever(vector_store)
                llm = create_llm()
                rag_chain = create_rag_chain(retriever, llm)

                with open(chat["pdf_path"], "rb") as pdf_file:
                    pdf_bytes = pdf_file.read()

                chat["pages"] = documents
                chat["chunks"] = chunks
                chat["vector_store"] = vector_store
                chat["retriever"] = retriever
                chat["rag_chain"] = rag_chain
                chat["pdf_hash"] = hashlib.sha256(pdf_bytes).hexdigest()

    except Exception as e:
        st.error(f"Could not restore saved PDF: {e}")

elif chat["pdf_path"] and not os.path.exists(chat["pdf_path"]):
    st.warning(
        "The saved PDF file could not be found. "
        "Please upload the document again."
    )


# ---------------- MAIN HEADER ----------------

st.markdown(
    '<div class="main-title">ResearchMate</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Your personal AI research assistant. '
    'Upload a PDF and explore it with questions.'
    '</div>',
    unsafe_allow_html=True,
)


# ---------------- DOCUMENT STATUS ----------------

if chat["vector_store"] is not None:

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("📄 Document", "Ready")

    with col2:
        st.metric("📑 Pages", len(chat["pages"]))

    with col3:
        st.metric("🧩 Chunks", len(chat["chunks"]))

elif chat["pdf_name"]:

    st.info(
        f"Saved document: {chat['pdf_name']}. "
        "Restoring document..."
    )

else:

    st.info("Upload a PDF to begin your research.")


st.divider()


# ---------------- CONVERSATION TITLE ----------------

st.markdown(f"### 💬 {chat['title']}")

st.divider()

# ---------------- DISPLAY CHAT ----------------

if chat["messages"]:

    for message in chat["messages"]:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                st.caption(
                    "📄 Source pages: "
                    + ", ".join(map(str, message["sources"]))
                )

else:

    st.markdown("""
    ### 👋 Welcome to ResearchMate!

    Upload a research paper or study PDF.

    Ask questions, understand complex topics,
    and explore your documents using AI.
    """)

# ---------------- PDF UPLOAD ----------------

st.divider()

st.markdown("### 📎 Upload your research PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF document",
    type=["pdf"],
    key=f"pdf_uploader_{active_id}",
)


# ---------------- PROCESS AND SAVE PDF ----------------

if uploaded_file is not None:
    pdf_bytes = uploaded_file.getvalue()
    current_hash = hashlib.sha256(pdf_bytes).hexdigest()

    if current_hash != chat["pdf_hash"]:
        with st.spinner("Processing your PDF with LangChain..."):
            try:
                safe_filename = uploaded_file.name.replace("\\\\", "/").split("/")[-1]
                pdf_path = os.path.join(
                    DOCUMENT_FOLDER,
                    f"{active_id}_{safe_filename}",
                )

                with open(pdf_path, "wb") as pdf_file:
                    pdf_file.write(pdf_bytes)

                documents = load_pdf(pdf_path)
                chunks = split_documents(documents)

                if not chunks:
                    os.remove(pdf_path)
                    st.error("No readable text found in this PDF.")
                    st.stop()

                vector_store = create_vector_store(chunks)
                retriever = create_retriever(vector_store)
                llm = create_llm()
                rag_chain = create_rag_chain(retriever, llm)

                old_pdf_path = chat.get("pdf_path")
                if (
                    old_pdf_path
                    and old_pdf_path != pdf_path
                    and os.path.exists(old_pdf_path)
                ):
                    os.remove(old_pdf_path)

                chat["pages"] = documents
                chat["chunks"] = chunks
                chat["vector_store"] = vector_store
                chat["retriever"] = retriever
                chat["rag_chain"] = rag_chain
                chat["pdf_name"] = safe_filename
                chat["pdf_path"] = pdf_path
                chat["pdf_hash"] = current_hash

                save_conversation(
                    active_id,
                    chat["title"],
                    chat["pdf_name"],
                    chat["pdf_path"],
                )

                st.success("PDF processed and saved successfully!")
                st.rerun()

            except Exception as e:
                st.error(f"PDF processing error: {e}")


# ---------------- QUESTION INPUT ----------------

st.divider()

st.markdown("### Ask your question")

with st.form(
    key=f"question_form_{active_id}",
    clear_on_submit=True,
):

    question = st.text_input(
        "Your question",
        placeholder="Ask anything about your uploaded PDF...",
        disabled=chat["vector_store"] is None,
        label_visibility="collapsed",
    )

    submitted = st.form_submit_button(
        "Send ➤",
        use_container_width=True,
        disabled=chat["vector_store"] is None,
    )


# ---------------- GENERATE ANSWER ----------------

if submitted and question.strip():
    try:
        with st.spinner("ResearchMate is thinking..."):
            # Retrieve source documents for display and invoke the LangChain RAG chain.
            retrieved_docs = chat["retriever"].invoke(question)
            response = chat["rag_chain"].invoke({"question": question})

            source_pages = set()
            for document in retrieved_docs:
                page = document.metadata.get("page")
                if page is not None:
                    # PyPDFLoader stores page numbers starting at zero.
                    source_pages.add(int(page) + 1)

            source_pages = sorted(source_pages)

        if not chat["messages"]:
            chat["title"] = question[:40]
            if len(question) > 40:
                chat["title"] += "..."

        save_conversation(
            active_id,
            chat["title"],
            chat["pdf_name"],
            chat["pdf_path"],
        )

        chat["messages"].append({
            "role": "user",
            "content": question,
        })
        save_message(active_id, "user", question)

        chat["messages"].append({
            "role": "assistant",
            "content": response,
            "sources": source_pages,
        })
        save_message(
            active_id,
            "assistant",
            response,
            ",".join(map(str, source_pages)),
        )

    except Exception as e:
        if not chat["messages"]:
            chat["title"] = question[:40]

        save_conversation(
            active_id,
            chat["title"],
            chat["pdf_name"],
            chat["pdf_path"],
        )

        chat["messages"].append({
            "role": "user",
            "content": question,
        })
        save_message(active_id, "user", question)

        error_message = f"Sorry, something went wrong: {e}"
        chat["messages"].append({
            "role": "assistant",
            "content": error_message,
            "sources": [],
        })
        save_message(active_id, "assistant", error_message)

    st.rerun()


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "ResearchMate | Python • Streamlit • SQLite • "
    "LangChain • FAISS • Hugging Face • Gemini"
)
