import sqlite3
import uuid
from langchain_core.messages import HumanMessage, AIMessage
import streamlit as st
from dotenv import load_dotenv
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_community.tools.tavily_search import TavilySearchResults
import yfinance as yf
import os

    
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


# -----------------defining tools----------------------
@tool
def search_internet(query:str)->str:
    """ use internet for searching querry like as news, recent updates ans what you do not know
    """
    search = TavilySearchResults(max_results=3,tavily_api_key=os.getenv("TAVILY_API_KEY"))
    result = search.invoke(query)
    return "\n\n".join([r["content"] for r in result])

@tool
def get_stock_price(symbol:str)->str:
    """ Get the current stock price for the given symbol (e.g. TSLA,AAPL etc)"""
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period='1d')
        if data.empty:
            return f"could not find the stock price{symbol}"
        price = data["close"].iloc[-1]
        return f"the price of {symbol} is ${price:.2f}"
    except Exception as e:
        return f"error in fetching the stock price {e}"
tools = [search_internet,get_stock_price]    


# ============================================================
#  Initialize LLM
# ============================================================
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0.7)
llm_with_tools = llm.bind_tools(tools)


# -------------------Agent Node---------------------------
def agent_node(state:State):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages" : [response]}





# ============================================================
# 4. Build graph + SQLite persistence
# ============================================================
builder = StateGraph(State)
builder.add_node("agent",agent_node)
builder.add_node("tools",ToolNode(tools))

# -----------------adding edges of the graph----------------
builder.add_edge(START,"agent")
builder.add_conditional_edges(
    "agent",
    tools_condition,
    {"tools": "tools","__end__":END}
)
builder.add_edge("tools","agent")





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
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        # Use updates mode to see step-by-step changes
        for event in graph.stream(
            {"messages": [("user", prompt)]},
            config=config,
            stream_mode="updates"
        ):
            for node_name, update in event.items():
                if node_name == "agent":
                    msg = update["messages"][-1]
                    if msg.tool_calls:
                        st.caption(f"🔧 Calling tools: {[t['name'] for t in msg.tool_calls]}")
                    elif msg.content:
                        st.markdown(text_from_content(msg.content))
                elif node_name == "tools":
                    st.caption("✅ Tool finished.")