import time
from datetime import datetime

import streamlit as st

from api_client import APIError, StudyAssistantClient

# --- Page Configuration ---
st.set_page_config(
    page_title="Study Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Modern ChatGPT / Gemini-Style Polish (Dark & Light Theme Safe) ---
st.markdown(
    """
    <style>
        /* Hide default Streamlit chrome for a clean product look */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }

        /* Centered reading column */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 5rem;
            max-width: 860px;
        }

        /* Welcome Hero when chat is empty */
        .hero-box {
            text-align: center;
            padding: 2.2rem 1rem 1.4rem 1rem;
        }
        .hero-title {
            font-size: 2.15rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 0.45rem;
        }
        .hero-sub {
            color: rgba(128, 128, 128, 0.92);
            font-size: 1rem;
            margin-bottom: 1.5rem;
        }

        /* Subtle rounded chat bubbles */
        [data-testid="stChatMessage"] {
            border-radius: 14px;
            padding: 0.85rem 1.1rem;
            margin-bottom: 0.65rem;
            border: 1px solid rgba(128, 128, 128, 0.14);
            line-height: 1.6;
        }

        /* Compact status pill in sidebar */
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 500;
            margin-bottom: 0.5rem;
        }
        .status-ok {
            background: rgba(16, 185, 129, 0.14);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        .status-warn {
            background: rgba(245, 158, 11, 0.14);
            color: #f59e0b;
            border: 1px solid rgba(245, 158, 11, 0.3);
        }
        .status-err {
            background: rgba(239, 68, 68, 0.14);
            color: #ef4444;
            border: 1px solid rgba(239, 68, 68, 0.3);
        }

        /* Sidebar section label */
        .sidebar-label {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: rgba(128, 128, 128, 0.85);
            margin: 1rem 0 0.45rem 0;
        }

        /* Subtle response timestamp */
        .meta-caption {
            color: rgba(128, 128, 128, 0.82);
            font-size: 0.78rem;
            margin-top: 0.4rem;
        }

        /* Left-align chat history buttons in sidebar */
        [data-testid="stSidebar"] button {
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_QUESTIONS = [
    ("OSI Model", "What are the seven layers of the OSI reference model?"),
    ("TCP Handshake", "How does the TCP three-way handshake establish a connection?"),
    ("TCP vs UDP", "What is the main difference between TCP and UDP?"),
    ("DNS Lookup", "How does DNS resolve a domain name to an IP address?"),
]

KNOWN_TOPICS = {
    "All Topics": None,
    "Computer Networks": "computer_networks",
}


def init_state() -> None:
    if "chat_counter" not in st.session_state:
        st.session_state.chat_counter = 1
    if "chats" not in st.session_state:
        st.session_state.chats = {
            "chat_1": {"title": "New Chat", "messages": []},
        }
    if "active_chat_id" not in st.session_state:
        st.session_state.active_chat_id = "chat_1"
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def create_new_chat() -> None:
    st.session_state.chat_counter += 1
    new_id = f"chat_{st.session_state.chat_counter}"
    st.session_state.chats[new_id] = {
        "title": "New Chat",
        "messages": [],
    }
    st.session_state.active_chat_id = new_id
    st.session_state.pending_prompt = None


def switch_chat(chat_id: str) -> None:
    st.session_state.active_chat_id = chat_id
    st.session_state.pending_prompt = None


def delete_chat(chat_id: str) -> None:
    if len(st.session_state.chats) <= 1:
        # Reset the single remaining chat cleanly
        st.session_state.chats[chat_id] = {"title": "New Chat", "messages": []}
        st.session_state.pending_prompt = None
        return

    del st.session_state.chats[chat_id]
    if st.session_state.active_chat_id == chat_id:
        st.session_state.active_chat_id = list(st.session_state.chats.keys())[-1]
    st.session_state.pending_prompt = None


def clear_active_chat() -> None:
    active_id = st.session_state.active_chat_id
    st.session_state.chats[active_id] = {"title": "New Chat", "messages": []}
    st.session_state.pending_prompt = None


def select_sample_question(question: str) -> None:
    st.session_state.pending_prompt = question


def build_markdown_export(title: str, messages: list[dict]) -> str:
    lines = [
        f"# Study Assistant Notes — {title}",
        f"_Exported on {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
        "",
    ]
    for msg in messages:
        if msg["role"] == "user":
            lines.append(f"## Q: {msg['content']}")
            lines.append("")
        else:
            lines.append(msg["content"])
            lines.append("")
    return "\n".join(lines)


def get_client() -> StudyAssistantClient | None:
    try:
        return StudyAssistantClient()
    except APIError as err:
        st.error(str(err))
        return None


init_state()
client = get_client()
active_chat = st.session_state.chats[st.session_state.active_chat_id]
active_messages = active_chat["messages"]

# --- Sidebar (ChatGPT / Gemini Style) ---
with st.sidebar:
    st.markdown("### 📘 Study Assistant")

    st.button("＋  New Chat", on_click=create_new_chat, use_container_width=True, type="primary")

    st.markdown('<div class="sidebar-label">Recent Chats</div>', unsafe_allow_html=True)
    # Show newest chats first
    for cid in reversed(list(st.session_state.chats.keys())):
        cdata = st.session_state.chats[cid]
        is_active = cid == st.session_state.active_chat_id
        col_chat, col_del = st.columns([5, 1], gap="small")
        with col_chat:
            st.button(
                f"💬  {cdata['title']}",
                key=f"select_{cid}",
                on_click=switch_chat,
                args=(cid,),
                use_container_width=True,
                type="primary" if is_active else "secondary",
            )
        with col_del:
            st.button(
                "🗑",
                key=f"del_{cid}",
                on_click=delete_chat,
                args=(cid,),
                help="Delete this chat",
                use_container_width=True,
            )

    st.markdown('<div class="sidebar-label">Study Topic</div>', unsafe_allow_html=True)
    topic_label = st.selectbox(
        "Topic",
        options=list(KNOWN_TOPICS.keys()),
        index=1,
        label_visibility="collapsed",
    )
    selected_topic = KNOWN_TOPICS[topic_label]

    st.markdown('<div class="sidebar-label">Current Chat</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="small")
    with c1:
        st.button(
            "Clear",
            on_click=clear_active_chat,
            use_container_width=True,
            disabled=not active_messages,
        )
    with c2:
        if active_messages:
            st.download_button(
                label="Export .md",
                data=build_markdown_export(active_chat["title"], active_messages),
                file_name="study_assistant_notes.md",
                mime="text/markdown",
                use_container_width=True,
            )
        else:
            st.button("Export .md", use_container_width=True, disabled=True)

    st.markdown('<div class="sidebar-label">System Status</div>', unsafe_allow_html=True)
    if client:
        try:
            health = client.check_health()
            if health.get("status") == "ok":
                st.markdown(
                    '<div class="status-pill status-ok">● API & LLM Online</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="status-pill status-warn">● API Degraded</div>',
                    unsafe_allow_html=True,
                )
        except APIError as err:
            st.markdown(
                '<div class="status-pill status-err">● Backend Offline</div>',
                unsafe_allow_html=True,
            )
            st.caption(str(err))

        if st.button("↻ Refresh Status", use_container_width=True):
            st.rerun()

# --- Main Area ---
if not active_messages:
    # Familiar empty-state welcome hero
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">📘 Study Assistant</div>
            <div class="hero-sub">What are we studying today? Ask any question from your textbooks for a grounded, cited answer.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(2, gap="medium")
    for idx, (tag, sample_q) in enumerate(SAMPLE_QUESTIONS):
        cols[idx % 2].button(
            f"**{tag}**\n\n{sample_q}",
            key=f"hero_sample_{st.session_state.active_chat_id}_{idx}",
            on_click=select_sample_question,
            args=(sample_q,),
            use_container_width=True,
        )
else:
    # Compact header + quick prompts drawer once conversation is underway
    st.markdown(f"### 📘 Study Assistant  ·  `{topic_label}`")
    with st.expander("Quick Sample Questions", expanded=False):
        cols = st.columns(2, gap="small")
        for idx, (tag, sample_q) in enumerate(SAMPLE_QUESTIONS):
            cols[idx % 2].button(
                f"{tag}: {sample_q}",
                key=f"bar_sample_{st.session_state.active_chat_id}_{idx}",
                on_click=select_sample_question,
                args=(sample_q,),
                use_container_width=True,
            )

# Render active chat history
for msg in active_messages:
    avatar = "🧑‍🎓" if msg["role"] == "user" else "📘"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("elapsed") is not None:
            st.markdown(
                f'<div class="meta-caption">Answered in {msg["elapsed"]:.1f}s • Grounded in study materials</div>',
                unsafe_allow_html=True,
            )

# Handle input from chat box OR any clicked sample question
typed_prompt = st.chat_input("Ask a question about Computer Networks...")
active_prompt = typed_prompt or st.session_state.pending_prompt
st.session_state.pending_prompt = None

if active_prompt:
    if not active_messages:
        short_title = active_prompt.strip()
        active_chat["title"] = short_title[:28] + ("..." if len(short_title) > 28 else "")

    active_messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(active_prompt)

    with st.chat_message("assistant", avatar="📘"):
        if not client:
            st.error("Cannot send request because API_BASE_URL is missing in frontend/.env.")
        else:
            start_time = time.perf_counter()
            try:
                with st.spinner("Searching your textbooks and writing a grounded answer..."):
                    result = client.ask(active_prompt, topic=selected_topic)
                elapsed = time.perf_counter() - start_time

                answer = result["answer"]
                st.markdown(answer)
                st.markdown(
                    f'<div class="meta-caption">Answered in {elapsed:.1f}s • Grounded in study materials</div>',
                    unsafe_allow_html=True,
                )

                active_messages.append({
                    "role": "assistant",
                    "content": answer,
                    "elapsed": elapsed,
                })
                st.rerun()
            except APIError as err:
                st.error(str(err))
