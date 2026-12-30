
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
    create_conversational_retriever,
    create_conversational_rag_chain,
    convert_chat_history,
)

from database import (
    create_tables,
    save_conversation,
    save_message,
    get_conversations,
    get_messages,
    delete_conversation,
    register_user,
    authenticate_user,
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


# ---------------- DATABASE SETUP ----------------

create_tables()

DOCUMENT_FOLDER = "documents"
os.makedirs(DOCUMENT_FOLDER, exist_ok=True)


# ---------------- AUTHENTICATION ----------------

if "user" not in st.session_state:
    st.session_state.user = None

if "auth_mode" not in st.session_state:
    st.session_state.auth_mode = "Login"


if st.session_state.user is None:

    st.markdown(
        '<div class="main-title">ResearchMate</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="subtitle">'
        'Your intelligent AI research workspace.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    left, center, right = st.columns([1, 1.5, 1])

    with center:

        st.markdown("## Welcome to ResearchMate")

        st.write(
            "Create an account or log in to access your "
            "private research workspace."
        )

        auth_mode = st.radio(
            "Choose an option",
            ["Login", "Register"],
            horizontal=True,
            key="auth_mode",
        )

        if auth_mode == "Login":

            with st.form("login_form"):

                email = st.text_input("Email address")

                password = st.text_input(
                    "Password",
                    type="password",
                )

                login_button = st.form_submit_button(
                    "Login",
                    use_container_width=True,
                )

            if login_button:

                if not email.strip() or not password:

                    st.error("Please enter your email and password.")

                else:

                    user = authenticate_user(
                        email.strip().lower(),
                        password,
                    )

                    if user:

                        st.session_state.user = user
                        st.session_state.processed_upload = None

                        st.success("Login successful!")
                        st.rerun()

                    else:

                        st.error(
                            "Invalid email or password. "
                            "Please try again."
                        )

        else:

            with st.form("register_form"):

                name = st.text_input("Full name")

                email = st.text_input("Email address")

                password = st.text_input(
                    "Create password",
                    type="password",
                )

                confirm_password = st.text_input(
                    "Confirm password",
                    type="password",
                )

                register_button = st.form_submit_button(
                    "Create account",
                    use_container_width=True,
                )

            if register_button:

                if not name.strip() or not email.strip():

                    st.error("Please fill in all required fields.")

                elif len(password) < 8:

                    st.error(
                        "Password must contain at least 8 characters."
                    )

                elif password != confirm_password:

                    st.error("Passwords do not match.")

                else:

                    new_user_id = str(uuid.uuid4())

                    try:

                        registered = register_user(
                            new_user_id,
                            name.strip(),
                            email.strip().lower(),
                            password,
                        )

                        if registered:

                            st.success(
                                "Account created successfully! "
                                "Please log in."
                            )

                            st.session_state.auth_mode = "Login"
                            st.rerun()

                        else:

                            st.error(
                                "This email address is already registered."
                            )

                    except Exception:

                        st.error(
                            "Registration failed. Please try again."
                        )

    st.stop()


# ---------------- CURRENT USER ----------------

user = st.session_state.user
user_id = user["id"]


# ---------------- BUILD CONVERSATIONAL RAG ----------------

def build_chat_rag_chain(retriever):

    llm = create_llm()

    history_aware_retriever = create_conversational_retriever(
        retriever,
        llm,
    )

    rag_chain = create_conversational_rag_chain(
        history_aware_retriever,
        llm,
    )

    return rag_chain


# ---------------- LOAD USER CONVERSATIONS ----------------

def load_user_chats():

    chats = {}

    saved_conversations = get_conversations(user_id)

    for chat_id, title, pdf_name, pdf_path in saved_conversations:

        saved_messages = get_messages(chat_id, user_id)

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

        chats[chat_id] = {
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

    return chats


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
        user_id=user_id,
    )



# ---------------- INITIALIZE USER WORKSPACE ----------------

if (
    st.session_state.get("workspace_user_id") != user_id
    or "chats" not in st.session_state
):

    st.session_state.chats = load_user_chats()

    st.session_state.active_chat_id = None

    st.session_state.workspace_user_id = user_id

    st.session_state.processed_upload = None

    # Open the most recent existing conversation.
    if st.session_state.chats:

        st.session_state.active_chat_id = next(
            reversed(st.session_state.chats)
        )

    else:

        # Create a chat only if the user has no conversations.
        create_chat()


if "processed_upload" not in st.session_state:
    st.session_state.processed_upload = None


# ---------------- ACTIVE CHAT ----------------

active_id = st.session_state.active_chat_id

chat = st.session_state.chats[active_id]

@st.dialog("Delete conversation?")
def confirm_delete_chat(chat_id):

    st.warning(
        "Are you sure you want to delete this conversation? "
        "Its saved PDF will also be deleted. This action cannot be undone."
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Cancel", use_container_width=True):
            st.rerun()

    with col2:
        if st.button(
            "Delete",
            type="primary",
            use_container_width=True,
        ):

            conversation = st.session_state.chats.get(chat_id)

            if conversation:

                pdf_path = conversation.get("pdf_path")

                user_folder = os.path.abspath(
                    os.path.join(DOCUMENT_FOLDER, user_id)
                )

                if pdf_path:
                    absolute_pdf_path = os.path.abspath(pdf_path)

                    if (
                        absolute_pdf_path.startswith(user_folder + os.sep)
                        and os.path.isfile(absolute_pdf_path)
                    ):
                        os.remove(absolute_pdf_path)

                delete_conversation(chat_id, user_id)
                del st.session_state.chats[chat_id]

                if chat_id == st.session_state.active_chat_id:
                    create_chat()

                st.session_state.processed_upload = None
                st.rerun()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("📚 ResearchMate")

    st.caption("Your private AI research workspace")

    st.markdown(f"**Logged in as:** {user['name']}")

    # Logout button
    if st.button("Logout", use_container_width=True):

        for key in [
            "user",
            "chats",
            "active_chat_id",
            "workspace_user_id",
            "processed_upload",
        ]:
            st.session_state.pop(key, None)

        st.rerun()

    st.divider()

    # New chat button
    if st.button("＋ New Chat", use_container_width=True):

        create_chat()
        st.session_state.processed_upload = None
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
                st.session_state.processed_upload = None
                st.rerun()

        with col2:

            if st.button(
                "✕",
                key=f"delete_{chat_id}",
                help="Delete conversation",
            ):

                confirm_delete_chat(chat_id)

    st.divider()

    st.caption("Your conversations are stored separately by account.")
    st.caption("Your uploaded PDFs are stored in your user folder.")



# ---------------- REFRESH ACTIVE CHAT ----------------

active_id = st.session_state.active_chat_id
chat = st.session_state.chats[active_id]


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

                rag_chain = build_chat_rag_chain(retriever)

                with open(chat["pdf_path"], "rb") as pdf_file:
                    pdf_bytes = pdf_file.read()

                chat["pages"] = documents
                chat["chunks"] = chunks
                chat["vector_store"] = vector_store
                chat["retriever"] = retriever
                chat["rag_chain"] = rag_chain
                chat["pdf_hash"] = hashlib.sha256(
                    pdf_bytes
                ).hexdigest()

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
    'Your intelligent workspace for exploring research papers and PDFs.'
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

if chat["pdf_name"] or chat["messages"]:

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

elif not chat["pdf_name"]:

    st.markdown("""
    <div style="
        background: white;
        padding: 35px;
        border-radius: 16px;
        border: 1px solid #e5eaf2;
        margin-top: 20px;
        margin-bottom: 25px;
    ">
        <h2 style="color:#172554; margin-bottom:10px;">
            👋 Welcome!
        </h2>
        <p style="color:#64748b; font-size:16px;">
            Your research journey starts here.
        </p>
        <p style="color:#475569;">
            Upload a research paper, study material, or any PDF.
            Ask questions and explore its contents with AI.
        </p>
        <p style="color:#64748b; font-size:14px;">
            📄 Document understanding &nbsp; • &nbsp;
            💬 Conversational Q&A &nbsp; • &nbsp;
            🔎 Source references
        </p>
    </div>
    """, unsafe_allow_html=True)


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

    upload_signature = (
        active_id,
        uploaded_file.name,
        current_hash,
    )

    if st.session_state.get("processed_upload") != upload_signature:

        if chat["pdf_name"] or chat["messages"]:

            create_chat()

            active_id = st.session_state.active_chat_id
            chat = st.session_state.chats[active_id]

        with st.spinner("Processing your PDF with LangChain..."):

            try:

                safe_filename = os.path.basename(
                    uploaded_file.name.replace("\\", "/")
                )

                user_folder = os.path.join(
                    DOCUMENT_FOLDER,
                    user_id,
                )

                os.makedirs(user_folder, exist_ok=True)

                pdf_path = os.path.join(
                    user_folder,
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
                rag_chain = build_chat_rag_chain(retriever)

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
                    user_id=user_id,
                )

                st.session_state.processed_upload = (
                    active_id,
                    uploaded_file.name,
                    current_hash,
                )

                st.success("PDF processed successfully!")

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


# ---------------- GENERATE CONVERSATIONAL ANSWER ----------------

if submitted and question.strip():

    try:

        with st.spinner("ResearchMate is thinking..."):

            chat_history = convert_chat_history(
                chat["messages"]
            )

            result = chat["rag_chain"]({
                "input": question,
                "chat_history": chat_history,
            })

            response = result["answer"]

            retrieved_docs = result["source_documents"]

            source_pages = set()

            for document in retrieved_docs:

                page = document.metadata.get("page")

                if page is not None:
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
            user_id=user_id,
        )

        chat["messages"].append({
            "role": "user",
            "content": question,
        })

        save_message(
            active_id,
            "user",
            question,
        )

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
            user_id=user_id,
        )

        chat["messages"].append({
            "role": "user",
            "content": question,
        })

        save_message(
            active_id,
            "user",
            question,
        )

        error_message = f"Sorry, something went wrong: {e}"

        chat["messages"].append({
            "role": "assistant",
            "content": error_message,
            "sources": [],
        })

        save_message(
            active_id,
            "assistant",
            error_message,
        )

    st.rerun()


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "ResearchMate | Python • Streamlit • SQLite • "
    "LangChain • FAISS • Hugging Face • Gemini"
)
