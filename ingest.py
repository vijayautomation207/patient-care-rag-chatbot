from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


def build_vector_db():

    # Load environment variables
    load_dotenv()

    # -----------------------------
    # Step 1 : Load PDF Documents
    # -----------------------------
    loader = PyPDFDirectoryLoader("docs")
    documents = loader.load()

    print(f"Total Pages Loaded : {len(documents)}")

    # -----------------------------
    # Step 2 : Split into Chunks
    # -----------------------------
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Total Chunks Created : {len(chunks)}")

    # -----------------------------
    # Step 3 : Create Embeddings
    # -----------------------------
    embedding_model = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    # -----------------------------
    # Step 4 : Store in ChromaDB
    # -----------------------------
    Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="chroma_db"
    )

    print("Vector Database Created Successfully!")


if __name__ == "__main__":
    build_vector_db()