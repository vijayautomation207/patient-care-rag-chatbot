import os

from dotenv import load_dotenv
from openai import OpenAI

# Load API key
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

text = "Patient Care provides Home Nursing services."

response = client.embeddings.create(
    model="text-embedding-3-small",
    input=text
)

embedding = response.data[0].embedding

print(f"Embedding Dimension : {len(embedding)}")

print("\nFirst 10 values:\n")

print(embedding[:10])