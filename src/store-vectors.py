import json
import chromadb
import os

INPUT_FILE = "extracted/Steps_to_Mastery_English_Grammar_embeddings.json"
DB_FOLDER = "vector_db"

print("Loading embeddings...")

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    embeddings = json.load(file)

print("Total embeddings:", len(embeddings))

print("Creating ChromaDB database...")

client = chromadb.PersistentClient(path=DB_FOLDER)

collection = client.get_or_create_collection(
    name="english_grammar",
    metadata={"hnsw:space": "cosine"}
)

print("Storing vectors...")

for item in embeddings:
    collection.upsert(
        ids=[str(item["id"])],
        documents=[item["content"]],
        embeddings=[item["embedding"]]
    )

print("\nStorage completed!")
print("Total stored vectors:", collection.count())
print("Database location:", os.path.abspath(DB_FOLDER))