import chromadb
from sentence_transformers import SentenceTransformer

DB_FOLDER = "vector_db"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Connecting to ChromaDB...")

client = chromadb.PersistentClient(path=DB_FOLDER)

collection = client.get_collection(
    name="english_grammar"
)

print("Database connected!")
print("Available chunks:", collection.count())

while True:
    question = input("\nAsk a grammar question (type exit to quit): ")

    if question.lower() == "exit":
        break

    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=5
    )

    print("\nRelevant grammar explanations:\n")

    for i, document in enumerate(results["documents"][0]):
        print(f"\n--- Result {i + 1} ---")
        print(document)

print("\nSearch closed.")