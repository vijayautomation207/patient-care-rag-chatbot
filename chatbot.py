from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from prompts import SYSTEM_PROMPT
from utils import create_context, get_sources

# Load environment variables
load_dotenv()

# Embedding model
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# Load vector database
vector_store = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# GPT model
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

print("Patient Care Chatbot Ready!")

chat_history = []

while True:

    question = input("\nAsk your question (type 'exit' to quit): ")
    chat_history.append(f"User: {question}")

    if question.lower() == "exit":
        break

    # Retrieve relevant chunks
    docs = vector_store.similarity_search(
        question,
        k=3
    )

    # Create context
    context = create_context(docs)
    conversation = "\n".join(chat_history)
    sources = get_sources(docs)

    # Prompt
    prompt = f"""
    {SYSTEM_PROMPT}

    Conversation History:
    --------------------
    {conversation}
    --------------------

    Context:
    --------------------
    {context}
    --------------------

    Current Question:
    {question}

    Answer:
    """

    response = llm.invoke(prompt)

    print("\nAnswer:\n")
    print(response.content)
    chat_history.append(f"Assistant: {response.content}")

    print("\nSources:")

    for source in sources:
        print(f"- {source}")