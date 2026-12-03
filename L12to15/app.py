import sqlite3
import uuid
from langchain_core.messages import HumanMessage, AIMessage
import streamlit as st
from dotenv import load_dotenv
    
# Load environment variables
load_dotenv()

# langgraph and langchain imports
from langgraph.graph import StateGraph,START,END
from langgraph.graph import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict, Annotated # it is use use to combined the previous and current data because LangGraph by default used override concept


# ============================================================
# 2. State definition (add_messages already used by you, keep unchanged)
# ============================================================
class State(TypedDict):
    messages: Annotated[list, add_messages]

# ============================================================
# 3. Initialize LLM
# ============================================================
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7)

def text_from_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    return ""


def chatbot_node(state: State):
    chunks = []
    for chunk in llm.stream(state["messages"]):
        chunks.append(chunk)

    if chunks:
        response = chunks[0]
        for chunk in chunks[1:]:
            response = response + chunk
        return {"messages": [response]}
    return {"messages": [AIMessage(content="No response was returned.")]}

# ============================================================
# 4. Build graph + SQLite persistence
# ============================================================
builder = StateGraph(State)
builder.add_node("chatbot", chatbot_node)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

# Key: use SqliteSaver instead of MemorySaver
DB_PATH = "chat_history.db"
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
checkpointer = SqliteSaver(conn)

graph = builder.compile(checkpointer=checkpointer)

with conn:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS threads (
            thread_id TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

# ============================================================
# 5. Streamlit UI: Sidebar to manage conversation threads
# ============================================================
st.set_page_config(page_title="LangGraph Gemini Chat", page_icon="💬")
st.title("💬 LangGraph + Gemini Chatbot")

# Initialize thread list in session_state
if "threads" not in st.session_state:
    rows = conn.execute(
        "SELECT thread_id, label FROM threads ORDER BY created_at"
    ).fetchall()
    st.session_state.threads = dict(rows)

if "current_thread" not in st.session_state:
    st.session_state.current_thread = None

# Sidebar: New conversation button
with st.sidebar:
    st.header("Conversations")
    
    if st.button("➕ New Chat", use_container_width=True):
        new_id = str(uuid.uuid4())[:8]
        label = f"Chat {len(st.session_state.threads) + 1}"
        with conn:
            conn.execute(
                "INSERT INTO threads (thread_id, label) VALUES (?, ?)",
                (new_id, label),
            )
        st.session_state.threads[new_id] = label
        st.session_state.current_thread = new_id
        st.rerun()
    
    # List existing conversation threads
    for tid, label in st.session_state.threads.items():
        if st.button(label, key=tid, use_container_width=True):
            st.session_state.current_thread = tid
            st.rerun()

# If no conversation is currently selected, prompt to create one
if st.session_state.current_thread is None:
    st.info("👈 Click 'New Chat' in the sidebar to start a conversation.")
    st.stop()

# Current conversation config
thread_id = st.session_state.current_thread
config = {"configurable": {"thread_id": thread_id}}

# ============================================================
# 6. Load and display current conversation history from SQLite
# ============================================================
# Directly get checkpoint from SQLite via checkpointer to restore message history
state = graph.get_state(config)
if state and state.values.get("messages"):
    history_messages = state.values["messages"]
else:
    history_messages = []

for msg in history_messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(text_from_content(msg.content))
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(text_from_content(msg.content))

# ============================================================
# 7. User input + streaming response
# ============================================================
if prompt := st.chat_input("Type your message..."):
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Streaming call to graph
    with st.chat_message("assistant"):
        def stream_response():
            for chunk, metadata in graph.stream(
                {"messages": [("user", prompt)]},
                config=config,
                stream_mode="messages"
            ):
                text = text_from_content(chunk.content)
                if text:
                    yield text
        
        response_text = st.write_stream(stream_response())