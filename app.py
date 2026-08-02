import os
from ingest import build_vector_db
import streamlit as st

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from prompts import SYSTEM_PROMPT
from utils import create_context, get_sources, create_chat_history

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Patient Care Chatbot",
    page_icon="🏥"
)

st.title("🏥 Patient Care At Home Chatbot")
# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

    # Display previous chat messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Create vector database if it doesn't exist
if not os.path.exists("chroma_db"):
    with st.spinner("Preparing knowledge base... Please wait."):
        build_vector_db()

# Load embedding model
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# Load vector database
vector_store = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# Load GPT model
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# User input
prompt = st.chat_input("Ask your question")
if prompt:
    st.session_state.messages.append(
    {
        "role": "user",
        "content": prompt
    }
)
    with st.chat_message("user"):
        st.markdown(prompt)

if prompt:

    docs = vector_store.similarity_search(
        prompt,
        k=3
    )

    context = create_context(docs)

    sources = get_sources(docs)
    chat_history = create_chat_history(
    st.session_state.messages[:-1]
)

    full_prompt = f"""
    {SYSTEM_PROMPT}
        
    Conversation History:
    ------------------
    {chat_history}
    ------------------

    Context:
    ------------------
    {context}
    ------------------

    Question:
    {prompt}

    Answer:
    """

    response = llm.invoke(full_prompt)

    with st.chat_message("assistant"):
        st.markdown(response.content)
    st.session_state.messages.append(
    {
        "role":"assistant",
        "content":response.content
    }
)

    st.subheader("Sources")

    for source in sources:
        st.write(f"• {source}")