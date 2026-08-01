# 🏥 Patient Care At Home AI Chatbot

An AI-powered chatbot built using Retrieval-Augmented Generation (RAG) that answers questions only from Patient Care At Home documents.

## Features

- GPT-4o-mini
- OpenAI Embeddings
- Chroma Vector Database
- PDF Knowledge Base
- Conversation Memory
- Streamlit Chat UI
- Source Citation
- Hallucination Prevention

## Tech Stack

- Python
- Streamlit
- LangChain
- OpenAI API
- ChromaDB

## Installation

```bash
pip install -r requirements.txt
```

## Create Vector Database

```bash
python ingest.py
```

## Run Chatbot

```bash
streamlit run app.py
```