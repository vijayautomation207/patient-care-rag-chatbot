import os


def create_context(docs):
    return "\n\n".join([doc.page_content for doc in docs])


def get_sources(docs):

    sources = []

    for doc in docs:

        filename = os.path.basename(doc.metadata.get("source", "Unknown"))

        page = doc.metadata.get("page", "N/A")

        sources.append(
            f"{filename} (Page {page + 1})"
        )

    return list(set(sources))

def create_chat_history(messages):

    history = ""

    for message in messages:
        history += f"{message['role'].capitalize()}: {message['content']}\n"

    return history