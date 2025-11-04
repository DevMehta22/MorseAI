import json, time
from openai import OpenAI
import pinecone

# Initialize clients
openai_client = OpenAI(api_key="YOUR_OPENAI_API_KEY")
pinecone.init(api_key="YOUR_PINECONE_API_KEY", environment="gcp-starter")

INDEX_NAME = "ncert_textbooks"

# Create Pinecone index if not exists
if INDEX_NAME not in pinecone.list_indexes():
    pinecone.create_index(
        name=INDEX_NAME,
        dimension=3072,
        metric="cosine",
        spec=pinecone.ServerlessSpec(cloud="aws", region="us-east-1")
    )
index = pinecone.Index(INDEX_NAME)

# Load manifest
with open("dataset_manifest.jsonl", "r", encoding="utf-8") as f:
    lines = f.readlines()

for line in lines:
    record = json.loads(line)
    text = record["text"]
    metadata = {
        "class": record["class"],
        "subject": record["subject"],
        "book_title": record["book_title"],
        "chapter": record["chapter"],
        "path": record["path"]
    }

    response = openai_client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    )
    vector = response.data[0].embedding

    # Upsert to Pinecone
    index.upsert(vectors=[{
        "id": record["chunk_id"],
        "values": vector,
        "metadata": metadata
    }])

    time.sleep(0.5)  # optional rate limit protection

print("✅ All embeddings uploaded successfully to Pinecone.")
