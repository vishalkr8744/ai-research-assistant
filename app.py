"""
AI Research Assistant — Main Streamlit Application
===================================================
Entry point. Run with:  streamlit run app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# ── Load environment variables first ─────────────────────────────────────────
load_dotenv()

# ── Page config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Internal imports ──────────────────────────────────────────────────────────
from agents import CitationAgent, QAAgent, ResearchAgent, SummarizationAgent
from database import DatabaseManager
from exports import ExportManager
from rag import DocumentProcessor, VectorStoreManager
from utils import (
    format_file_size,
    format_timestamp,
    hash_password,
    init_session_state,
    is_authenticated,
    is_valid_pdf,
    login_user,
    logout_user,
    setup_logger,
    validate_email,
    validate_password_strength,
    validate_username,
    verify_password,
)

logger = setup_logger()

# ── Ensure required directories exist ────────────────────────────────────────
for d in ("uploads", "vectorstore", "exports", "logs", "database", "assets"):
    Path(d).mkdir(exist_ok=True)

# ── Custom CSS ────────────────────────────────────────────────────────────────
def inject_css() -> None:
    st.markdown(
        """
        <style>
        /* ── Global ── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #1e3a5f 100%);
        }
        [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
        [data-testid="stSidebar"] .stButton > button {
            background: transparent;
            border: 1px solid #334155;
            color: #e2e8f0 !important;
            border-radius: 8px;
            width: 100%;
            text-align: left;
            padding: 0.5rem 1rem;
            transition: all 0.2s;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            background: #1e40af;
            border-color: #3b82f6;
        }

        /* ── Metric cards ── */
        [data-testid="metric-container"] {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        }

        /* ── Chat bubbles ── */
        .user-bubble {
            background: #1e40af;
            color: white;
            border-radius: 18px 18px 4px 18px;
            padding: 0.75rem 1rem;
            margin: 0.4rem 0;
            max-width: 78%;
            margin-left: auto;
            word-wrap: break-word;
        }
        .assistant-bubble {
            background: #f1f5f9;
            color: #0f172a;
            border-radius: 18px 18px 18px 4px;
            padding: 0.75rem 1rem;
            margin: 0.4rem 0;
            max-width: 85%;
            word-wrap: break-word;
        }

        /* ── Cards ── */
        .info-card {
            background: white;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.2rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }

        /* ── Buttons ── */
        .stButton > button {
            border-radius: 8px;
            font-weight: 500;
            transition: all 0.2s;
        }
        .stButton > button:hover { transform: translateY(-1px); }

        /* ── Section headers ── */
        .section-header {
            font-size: 1.4rem;
            font-weight: 700;
            color: #0f172a;
            margin-bottom: 0.25rem;
        }
        .section-sub {
            font-size: 0.9rem;
            color: #64748b;
            margin-bottom: 1.5rem;
        }

        /* ── Page header banner ── */
        .page-banner {
            background: linear-gradient(135deg, #1e3a5f 0%, #1e40af 100%);
            color: white;
            padding: 1.5rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.5rem;
        }
        .page-banner h2 { margin: 0; font-size: 1.5rem; }
        .page-banner p  { margin: 0.25rem 0 0; opacity: 0.85; font-size: 0.9rem; }

        /* ── Success / warning pills ── */
        .pill-green {
            display: inline-block;
            background: #dcfce7; color: #166534;
            border-radius: 20px; padding: 2px 12px; font-size: 0.8rem;
        }
        .pill-blue {
            display: inline-block;
            background: #dbeafe; color: #1e40af;
            border-radius: 20px; padding: 2px 12px; font-size: 0.8rem;
        }
        .pill-red {
            display: inline-block;
            background: #fee2e2; color: #991b1b;
            border-radius: 20px; padding: 2px 12px; font-size: 0.8rem;
        }

        /* Hide Streamlit chrome ── */
        #MainMenu, footer, header { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ── Cached singletons ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="🗄️ Initialising database…")
def get_db() -> DatabaseManager:
    db = DatabaseManager()
    db.init_db()
    return db


@st.cache_resource(show_spinner="🧠 Loading embedding model…")
def get_vsm() -> VectorStoreManager:
    return VectorStoreManager()


@st.cache_resource
def get_doc_processor() -> DocumentProcessor:
    return DocumentProcessor()


@st.cache_resource
def get_export_manager() -> ExportManager:
    return ExportManager()


def get_agents() -> dict:
    """Return a dict of agent instances (recreated per session for API key freshness)."""
    key = os.getenv("GROQ_API_KEY", "")
    return {
        "research": ResearchAgent(api_key=key),
        "summarization": SummarizationAgent(api_key=key),
        "qa": QAAgent(api_key=key),
        "citation": CitationAgent(api_key=key),
    }


# ── Auth pages ────────────────────────────────────────────────────────────────
def page_auth() -> None:
    """Render the login / registration page."""
    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        st.markdown(
            "<div style='text-align:center;padding:2rem 0 1rem'>"
            "<span style='font-size:3rem'>🔬</span>"
            "<h1 style='color:#1e3a5f;margin:0'>AI Research Assistant</h1>"
            "<p style='color:#64748b'>Powered by Groq · LangChain · FAISS</p>"
            "</div>",
            unsafe_allow_html=True,
        )

        tab_login, tab_reg = st.tabs(["🔑 Sign In", "📝 Register"])

        db = get_db()

        # ── Login ──────────────────────────────────────────────────────────
        with tab_login:
            st.markdown("<br>", unsafe_allow_html=True)
            username = st.text_input("Username", key="login_username", placeholder="your_username")
            password = st.text_input("Password", type="password", key="login_password", placeholder="••••••••")
            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("Sign In", use_container_width=True, type="primary"):
                if not username or not password:
                    st.error("Please enter both username and password.")
                else:
                    user = db.get_user_by_username(username.strip())
                    if user and verify_password(password, user.password_hash):
                        login_user(user.id, user.username, user.email)
                        st.success(f"Welcome back, {user.username}! 👋")
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

        # ── Register ───────────────────────────────────────────────────────
        with tab_reg:
            st.markdown("<br>", unsafe_allow_html=True)
            r_username = st.text_input("Username", key="reg_username", placeholder="choose_username")
            r_email = st.text_input("Email", key="reg_email", placeholder="you@example.com")
            r_pw1 = st.text_input("Password", type="password", key="reg_pw1", placeholder="••••••••")
            r_pw2 = st.text_input("Confirm Password", type="password", key="reg_pw2", placeholder="••••••••")
            st.markdown("<br>", unsafe_allow_html=True)

            if st.button("Create Account", use_container_width=True, type="primary"):
                errors: list[str] = []

                u_ok, u_msg = validate_username(r_username.strip())
                if not u_ok:
                    errors.append(u_msg)
                if not validate_email(r_email.strip()):
                    errors.append("Please enter a valid email address.")
                pw_ok, pw_msg = validate_password_strength(r_pw1)
                if not pw_ok:
                    errors.append(pw_msg)
                if r_pw1 != r_pw2:
                    errors.append("Passwords do not match.")
                if db.user_exists(r_username.strip(), r_email.strip()):
                    errors.append("Username or email is already registered.")

                if errors:
                    for e in errors:
                        st.error(e)
                else:
                    pw_hash = hash_password(r_pw1)
                    user = db.create_user(r_username.strip(), r_email.strip(), pw_hash)
                    if user:
                        st.success("Account created! Please sign in.")
                        logger.info("New user registered: %s", r_username)
                    else:
                        st.error("Registration failed. Please try again.")


# ── Sidebar ───────────────────────────────────────────────────────────────────
def render_sidebar() -> str:
    """Render sidebar navigation; return the selected page name."""
    with st.sidebar:
        st.markdown(
            "<div style='text-align:center;padding:1rem 0'>"
            "<span style='font-size:2rem'>🔬</span><br>"
            "<b style='font-size:1.1rem'>Research Assistant</b><br>"
            "<span style='font-size:0.8rem;opacity:0.7'>AI-Powered · Multi-Agent</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.divider()

        # User info
        st.markdown(
            f"<div style='background:#1e40af22;border-radius:8px;padding:0.6rem 0.8rem;margin-bottom:1rem'>"
            f"👤 <b>{st.session_state.get('username','')}</b><br>"
            f"<span style='font-size:0.75rem;opacity:0.7'>{st.session_state.get('email','')}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        nav_items = [
            ("📊", "Dashboard"),
            ("📤", "Upload Documents"),
            ("💬", "Chat"),
            ("🔬", "Research Tools"),
            ("📁", "My Documents"),
            ("⬇️", "Export"),
        ]

        current = st.session_state.get("current_page", "Dashboard")
        selected = current

        for icon, label in nav_items:
            btn_label = f"{icon}  {label}"
            if st.button(btn_label, key=f"nav_{label}", use_container_width=True):
                selected = label

        st.divider()

        # Vector store status
        vsm = get_vsm()
        uid = st.session_state.get("user_id")
        if uid:
            vec_count = vsm.get_vector_count(uid)
            status = "🟢 Ready" if vec_count > 0 else "🟡 No docs"
            st.markdown(
                f"<div style='font-size:0.8rem;opacity:0.75'>"
                f"Vector DB: {status}<br>Vectors: {vec_count:,}</div>",
                unsafe_allow_html=True,
            )

        st.divider()
        if st.button("🚪 Logout", use_container_width=True):
            logout_user()
            st.rerun()

        st.markdown(
            "<div style='font-size:0.7rem;opacity:0.5;text-align:center;margin-top:1rem'>"
            "Groq · LangChain · FAISS<br>openai/gpt-oss-120b</div>",
            unsafe_allow_html=True,
        )

    return selected


# ── Page: Dashboard ───────────────────────────────────────────────────────────
def page_dashboard() -> None:
    st.markdown(
        "<div class='page-banner'><h2>📊 Dashboard</h2>"
        "<p>Welcome back! Here's your research overview.</p></div>",
        unsafe_allow_html=True,
    )

    db = get_db()
    uid = st.session_state.user_id
    stats = db.get_user_stats(uid)

    # Metrics row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("📄 Documents", stats["total_docs"])
    with c2:
        st.metric("🧩 Chunks", f"{stats['total_chunks']:,}")
    with c3:
        st.metric("📃 Pages", stats["total_pages"])
    with c4:
        st.metric("💬 Conversations", stats["total_conversations"])
    with c5:
        st.metric("✉️ Messages", stats["total_messages"])

    st.divider()

    col_a, col_b = st.columns([1.4, 1])

    with col_a:
        st.markdown("### 🕐 Recent Conversations")
        conversations = db.get_conversations_for_user(uid)
        if conversations:
            for conv in conversations[:5]:
                msgs = db.get_messages_for_conversation(conv.id)
                last = msgs[-1].content[:80] + "…" if msgs else "No messages yet"
                st.markdown(
                    f"<div class='info-card'>"
                    f"<b>{conv.title}</b><br>"
                    f"<span style='color:#64748b;font-size:0.85rem'>{last}</span><br>"
                    f"<span style='font-size:0.75rem;color:#94a3b8'>{format_timestamp(conv.updated_at)}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No conversations yet. Start chatting in the Chat page! 💬")

    with col_b:
        st.markdown("### 📄 Recent Uploads")
        docs = db.get_documents_for_user(uid)
        if docs:
            for doc in docs[:5]:
                st.markdown(
                    f"<div class='info-card'>"
                    f"<b>📄 {doc.filename}</b><br>"
                    f"<span class='pill-blue'>{doc.page_count} pages</span> "
                    f"<span class='pill-green'>{doc.chunk_count} chunks</span><br>"
                    f"<span style='font-size:0.75rem;color:#94a3b8'>"
                    f"{format_file_size(doc.file_size)} · {format_timestamp(doc.uploaded_at)}"
                    f"</span></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No documents uploaded yet. Go to **Upload Documents**! 📤")

    st.divider()
    st.markdown("### 🚀 Quick Actions")
    qa, qb, qc = st.columns(3)
    with qa:
        if st.button("📤 Upload PDF", use_container_width=True):
            st.session_state.current_page = "Upload Documents"
            st.rerun()
    with qb:
        if st.button("💬 New Chat", use_container_width=True):
            st.session_state.current_page = "Chat"
            st.session_state.current_conversation_id = None
            st.session_state.messages = []
            st.rerun()
    with qc:
        if st.button("🔬 Research Tools", use_container_width=True):
            st.session_state.current_page = "Research Tools"
            st.rerun()


# ── Page: Upload Documents ─────────────────────────────────────────────────────
def page_upload() -> None:
    st.markdown(
        "<div class='page-banner'><h2>📤 Upload Documents</h2>"
        "<p>Upload PDF files to build your knowledge base.</p></div>",
        unsafe_allow_html=True,
    )

    uid = st.session_state.user_id
    db = get_db()
    processor = get_doc_processor()
    vsm = get_vsm()

    # Check API key
    if not os.getenv("GROQ_API_KEY"):
        st.warning("⚠️ GROQ_API_KEY is not set. Chat features will be unavailable, but document upload will still work.")

    uploaded_files = st.file_uploader(
        "Drop PDF files here",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF files (max 200 MB each).",
    )

    col_settings, col_info = st.columns([1, 1])
    with col_settings:
        chunk_size = st.slider("Chunk Size (characters)", 500, 2000, 1000, 100)
        chunk_overlap = st.slider("Chunk Overlap (characters)", 50, 500, 200, 50)
    with col_info:
        st.markdown(
            "<div class='info-card'>"
            "📌 <b>Tips</b><br>"
            "• <b>Chunk Size</b>: Smaller = more precise search, larger = more context<br>"
            "• <b>Overlap</b>: Prevents information loss at chunk boundaries<br>"
            "• Recommended: 1000 / 200 for research papers"
            "</div>",
            unsafe_allow_html=True,
        )

    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} file(s) selected:**")
        for f in uploaded_files:
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.text(f"📄 {f.name}")
            with col2:
                st.text(format_file_size(f.size))
            with col3:
                valid = is_valid_pdf(f.read(4))
                f.seek(0)
                st.markdown(
                    f"<span class='{'pill-green' if valid else 'pill-red'}'>"
                    f"{'✓ Valid' if valid else '✗ Invalid'}</span>",
                    unsafe_allow_html=True,
                )

        st.markdown("")
        if st.button("⚡ Process & Embed Documents", type="primary", use_container_width=True):
            custom_processor = DocumentProcessor(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            all_chunks = []
            results = {}

            progress = st.progress(0, text="Starting…")
            total = len(uploaded_files)

            for i, f in enumerate(uploaded_files):
                progress.progress((i) / total, text=f"Processing {f.name}…")
                f.seek(0)
                raw = f.read()

                if not is_valid_pdf(raw):
                    results[f.name] = {"error": "Not a valid PDF", "pages": 0, "chunks": 0}
                    continue

                try:
                    # Save to disk
                    saved_path = custom_processor.save_pdf_to_disk(raw, f.name, uid)

                    # Process
                    chunks, pages, n_chunks = custom_processor.process_pdf_bytes(
                        raw, f.name, user_id=uid
                    )
                    all_chunks.extend(chunks)

                    # Record in DB
                    db.add_document(
                        user_id=uid,
                        filename=f.name,
                        file_path=saved_path,
                        file_size=len(raw),
                        chunk_count=n_chunks,
                        page_count=pages,
                    )
                    results[f.name] = {"error": None, "pages": pages, "chunks": n_chunks}
                except Exception as exc:
                    logger.error("Upload error for %s: %s", f.name, exc)
                    results[f.name] = {"error": str(exc), "pages": 0, "chunks": 0}

            progress.progress(0.9, text="Embedding documents…")
            if all_chunks:
                try:
                    total_vecs = vsm.add_documents(uid, all_chunks)
                    st.session_state.vector_store_loaded = True
                except Exception as exc:
                    st.error(f"Embedding failed: {exc}")
                    logger.error("Embedding error: %s", exc)

            progress.progress(1.0, text="Done!")

            st.markdown("### Results")
            for fname, res in results.items():
                if res["error"]:
                    st.error(f"❌ **{fname}** — {res['error']}")
                else:
                    st.success(
                        f"✅ **{fname}** — {res['pages']} pages, {res['chunks']} chunks embedded"
                    )

    st.divider()
    st.markdown("### 📚 Uploaded Documents")
    docs = db.get_documents_for_user(uid)
    if docs:
        for doc in docs:
            with st.expander(f"📄 {doc.filename}"):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Pages", doc.page_count)
                c2.metric("Chunks", doc.chunk_count)
                c3.metric("Size", format_file_size(doc.file_size))
                c4.metric("Uploaded", format_timestamp(doc.uploaded_at))
    else:
        st.info("No documents uploaded yet.")


# ── Page: Chat ────────────────────────────────────────────────────────────────
def page_chat() -> None:
    uid = st.session_state.user_id
    db = get_db()
    vsm = get_vsm()

    # ── Sidebar: Conversation list ────────────────────────────────────────────
    with st.sidebar:
        st.markdown("---")
        st.markdown("**💬 Conversations**")
        if st.button("➕ New Chat", use_container_width=True):
            new_conv = db.create_conversation(uid, "New Conversation")
            if new_conv:
                st.session_state.current_conversation_id = new_conv.id
                st.session_state.messages = []
                st.rerun()

        convs = db.get_conversations_for_user(uid)
        for conv in convs[:10]:
            label = conv.title[:28] + "…" if len(conv.title) > 28 else conv.title
            active = conv.id == st.session_state.get("current_conversation_id")
            style = "background:#1e40af;border-color:#3b82f6;" if active else ""
            if st.button(f"{'▶ ' if active else ''}{label}", key=f"conv_{conv.id}", use_container_width=True):
                st.session_state.current_conversation_id = conv.id
                msgs = db.get_messages_for_conversation(conv.id)
                st.session_state.messages = [
                    {"role": m.role, "content": m.content} for m in msgs
                ]
                st.rerun()

    # ── Main chat area ────────────────────────────────────────────────────────
    st.markdown(
        "<div class='page-banner'><h2>💬 Chat with your Documents</h2>"
        "<p>Ask questions and get answers grounded in your uploaded PDFs.</p></div>",
        unsafe_allow_html=True,
    )

    if not vsm.has_store(uid):
        st.warning("📂 No documents in your knowledge base. Please upload PDFs first.")
        if st.button("Go to Upload →"):
            st.session_state.current_page = "Upload Documents"
            st.rerun()
        return

    if not os.getenv("GROQ_API_KEY"):
        st.error("❌ GROQ_API_KEY is not configured. Add it to your .env file.")
        return

    # Ensure active conversation
    if not st.session_state.get("current_conversation_id"):
        conv = db.create_conversation(uid, "New Conversation")
        if conv:
            st.session_state.current_conversation_id = conv.id

    conv_id = st.session_state.current_conversation_id

    # Rename conversation
    with st.expander("✏️ Rename this conversation", expanded=False):
        new_title = st.text_input("Title", key="conv_rename")
        if st.button("Save Title") and new_title.strip():
            db.update_conversation_title(conv_id, new_title.strip())
            st.success("Renamed!")
            st.rerun()

    # Display messages
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
                st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Ask anything about your documents…"):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        db.add_message(conv_id, "user", prompt)

        # Auto-title first message
        if len(st.session_state.messages) == 1:
            title = prompt[:50] + ("…" if len(prompt) > 50 else "")
            db.update_conversation_title(conv_id, title)

        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)

        # Retrieve context + generate answer
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🔍 Searching documents…"):
                try:
                    docs = vsm.similarity_search(uid, prompt, k=5)
                    context = vsm.format_context(docs)

                    agents = get_agents()
                    history = st.session_state.messages[:-1]  # exclude current prompt
                    answer = agents["qa"].run(prompt, context, chat_history=history)

                    st.markdown(answer)

                    # Show retrieved sources
                    if docs:
                        with st.expander("📚 Sources", expanded=False):
                            for i, doc in enumerate(docs, 1):
                                src = doc.metadata.get("filename", "Unknown")
                                page = doc.metadata.get("page", "?")
                                st.markdown(
                                    f"**[{i}]** {src} — Page {page}\n\n"
                                    f"> {doc.page_content[:200]}…"
                                )

                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    db.add_message(conv_id, "assistant", answer)

                except Exception as exc:
                    err_msg = f"⚠️ Error: {exc}"
                    st.error(err_msg)
                    logger.error("Chat error: %s", exc)


# ── Page: Research Tools ──────────────────────────────────────────────────────
def page_research_tools() -> None:
    st.markdown(
        "<div class='page-banner'><h2>🔬 Research Tools</h2>"
        "<p>Advanced AI analysis: summaries, insights, FAQs, citations, and more.</p></div>",
        unsafe_allow_html=True,
    )

    uid = st.session_state.user_id
    db = get_db()
    vsm = get_vsm()

    if not vsm.has_store(uid):
        st.warning("📂 Upload documents first to use Research Tools.")
        return

    if not os.getenv("GROQ_API_KEY"):
        st.error("❌ GROQ_API_KEY not configured.")
        return

    docs_list = db.get_documents_for_user(uid)
    if not docs_list:
        st.info("No documents found. Upload PDFs first.")
        return

    # Document selection
    col_sel, col_k = st.columns([2, 1])
    with col_sel:
        doc_names = ["🌐 All Documents"] + [d.filename for d in docs_list]
        selected_doc = st.selectbox("Select Document", doc_names)
    with col_k:
        k_chunks = st.slider("Chunks to retrieve", 3, 20, 8)

    # Tool selection
    tool = st.radio(
        "Choose Tool",
        [
            "📝 Summary",
            "💡 Key Insights",
            "❓ Generate FAQs",
            "✅ Action Items",
            "🔗 Citations",
            "🔬 Deep Research",
        ],
        horizontal=True,
    )

    focus = ""
    if tool in ("📝 Summary", "🔬 Deep Research"):
        focus = st.text_input(
            "Optional focus / query",
            placeholder="e.g. 'focus on methodology' or 'summarise findings'",
        )

    citation_style = "APA"
    if tool == "🔗 Citations":
        citation_style = st.selectbox("Citation Style", ["APA", "MLA", "Chicago"])

    if st.button("⚡ Run Analysis", type="primary", use_container_width=True):
        with st.spinner("🤖 Agents working…"):
            try:
                query = focus or tool.split(" ", 1)[1]

                # Retrieve relevant context
                if selected_doc == "🌐 All Documents":
                    retrieved = vsm.similarity_search(uid, query or "summary overview", k=k_chunks)
                else:
                    retrieved = vsm.similarity_search(uid, query or selected_doc, k=k_chunks)
                    retrieved = [
                        d for d in retrieved
                        if d.metadata.get("filename") == selected_doc
                    ] or retrieved

                context = vsm.format_context(retrieved, max_chars=6000)
                agents = get_agents()
                result = ""

                if tool == "📝 Summary":
                    result = agents["summarization"].run(context, focus=focus)
                elif tool == "💡 Key Insights":
                    result = agents["research"].generate_key_insights(context)
                elif tool == "❓ Generate FAQs":
                    result = agents["qa"].generate_faq(context)
                elif tool == "✅ Action Items":
                    result = agents["research"].generate_action_items(context)
                elif tool == "🔗 Citations":
                    result = agents["citation"].extract_citations(context, style=citation_style)
                elif tool == "🔬 Deep Research":
                    result = agents["research"].run(focus or "comprehensive research analysis", context)

                st.session_state.research_output = {
                    "tool": tool,
                    "result": result,
                    "doc": selected_doc,
                }

            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                logger.error("Research tool error: %s", exc)

    # Display results
    if st.session_state.get("research_output"):
        out = st.session_state.research_output
        st.divider()
        st.markdown(f"### {out['tool']} — *{out['doc']}*")
        st.markdown(out["result"])

        # Export this result
        st.divider()
        st.markdown("#### Export this result")
        em = get_export_manager()
        ex1, ex2 = st.columns(2)
        with ex1:
            pdf_bytes = em.export_to_pdf(
                content=out["result"],
                title=f"{out['tool']} — {out['doc']}",
                subtitle=f"AI Research Assistant · {format_timestamp()}",
                metadata={"Document": out["doc"], "Tool": out["tool"]},
            )
            st.download_button(
                "⬇️ Download PDF",
                data=pdf_bytes,
                file_name=f"research_{out['tool'].split()[1].lower()}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with ex2:
            txt_bytes = em.export_to_txt(
                content=out["result"],
                title=f"{out['tool']} — {out['doc']}",
                metadata={"Document": out["doc"], "Tool": out["tool"]},
            )
            st.download_button(
                "⬇️ Download TXT",
                data=txt_bytes,
                file_name=f"research_{out['tool'].split()[1].lower()}.txt",
                mime="text/plain",
                use_container_width=True,
            )


# ── Page: My Documents ────────────────────────────────────────────────────────
def page_documents() -> None:
    st.markdown(
        "<div class='page-banner'><h2>📁 My Documents</h2>"
        "<p>Manage your uploaded PDF knowledge base.</p></div>",
        unsafe_allow_html=True,
    )

    uid = st.session_state.user_id
    db = get_db()
    vsm = get_vsm()
    docs = db.get_documents_for_user(uid)

    if not docs:
        st.info("No documents uploaded yet.")
        return

    total_size = sum(d.file_size for d in docs)
    total_pages = sum(d.page_count for d in docs)
    total_chunks = sum(d.chunk_count for d in docs)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Documents", len(docs))
    c2.metric("Total Pages", total_pages)
    c3.metric("Total Chunks", f"{total_chunks:,}")
    c4.metric("Total Size", format_file_size(total_size))

    st.divider()

    for doc in docs:
        col_info, col_meta, col_act = st.columns([3, 2, 1])
        with col_info:
            st.markdown(f"**📄 {doc.filename}**")
            st.caption(f"Uploaded {format_timestamp(doc.uploaded_at)}")
        with col_meta:
            st.markdown(
                f"<span class='pill-blue'>{doc.page_count} pages</span> "
                f"<span class='pill-green'>{doc.chunk_count} chunks</span> "
                f"<span class='pill-blue'>{format_file_size(doc.file_size)}</span>",
                unsafe_allow_html=True,
            )
        with col_act:
            if st.button("🗑️ Delete", key=f"del_{doc.id}"):
                db.delete_document(doc.id)
                # Remove file from disk
                try:
                    Path(doc.file_path).unlink(missing_ok=True)
                except Exception:
                    pass
                st.warning(f"Deleted {doc.filename}. Rebuild the vector store to reflect changes.")
                st.rerun()
        st.markdown("---")

    if st.button("🗑️ Delete All Documents & Reset Vector Store", type="secondary"):
        for doc in docs:
            db.delete_document(doc.id)
            try:
                Path(doc.file_path).unlink(missing_ok=True)
            except Exception:
                pass
        vsm.delete_store(uid)
        st.session_state.vector_store_loaded = False
        st.success("All documents deleted and vector store reset.")
        st.rerun()


# ── Page: Export ──────────────────────────────────────────────────────────────
def page_export() -> None:
    st.markdown(
        "<div class='page-banner'><h2>⬇️ Export</h2>"
        "<p>Download your conversations and research outputs.</p></div>",
        unsafe_allow_html=True,
    )

    uid = st.session_state.user_id
    db = get_db()
    em = get_export_manager()
    username = st.session_state.get("username", "User")

    tab_chat, tab_report = st.tabs(["💬 Export Chat", "📄 Export Custom Report"])

    with tab_chat:
        convs = db.get_conversations_for_user(uid)
        if not convs:
            st.info("No conversations to export.")
        else:
            selected = st.selectbox(
                "Select Conversation",
                options=convs,
                format_func=lambda c: f"{c.title} ({format_timestamp(c.updated_at)})",
            )
            fmt = st.radio("Format", ["PDF", "TXT"], horizontal=True)

            if st.button("⚡ Generate Export", type="primary"):
                msgs = db.get_messages_for_conversation(selected.id)
                msg_dicts = [{"role": m.role, "content": m.content} for m in msgs]

                if not msg_dicts:
                    st.warning("No messages in this conversation.")
                else:
                    if fmt == "PDF":
                        data = em.export_chat_to_pdf(msg_dicts, selected.title, username)
                        st.download_button(
                            "⬇️ Download PDF",
                            data=data,
                            file_name=f"chat_{selected.id}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                        )
                    else:
                        data = em.export_chat_to_txt(msg_dicts, selected.title, username)
                        st.download_button(
                            "⬇️ Download TXT",
                            data=data,
                            file_name=f"chat_{selected.id}.txt",
                            mime="text/plain",
                            use_container_width=True,
                        )

    with tab_report:
        st.markdown("Paste or type any research content to export as a formatted document.")
        report_title = st.text_input("Report Title", value="My Research Report")
        report_body = st.text_area("Report Content (Markdown supported)", height=300)
        report_fmt = st.radio("Format ", ["PDF", "TXT"], horizontal=True)

        if st.button("⚡ Generate Report", type="primary") and report_body.strip():
            if report_fmt == "PDF":
                data = em.export_to_pdf(
                    content=report_body,
                    title=report_title,
                    author=username,
                    metadata={"Author": username, "Created": format_timestamp()},
                )
                st.download_button(
                    "⬇️ Download PDF",
                    data=data,
                    file_name="report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                data = em.export_to_txt(
                    content=report_body,
                    title=report_title,
                    author=username,
                    metadata={"Author": username},
                )
                st.download_button(
                    "⬇️ Download TXT",
                    data=data,
                    file_name="report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )


# ── Main Router ───────────────────────────────────────────────────────────────
def main() -> None:
    inject_css()
    init_session_state()

    if not is_authenticated():
        page_auth()
        return

    selected_page = render_sidebar()
    if selected_page != st.session_state.get("current_page"):
        st.session_state.current_page = selected_page
        st.rerun()

    page = st.session_state.get("current_page", "Dashboard")

    if page == "Dashboard":
        page_dashboard()
    elif page == "Upload Documents":
        page_upload()
    elif page == "Chat":
        page_chat()
    elif page == "Research Tools":
        page_research_tools()
    elif page == "My Documents":
        page_documents()
    elif page == "Export":
        page_export()
    else:
        page_dashboard()


if __name__ == "__main__":
    main()
