
import chromadb
import json
import sys

DB_FOLDER = "vector_db"

print("Connecting to ChromaDB...", file=sys.stderr)

client = chromadb.PersistentClient(path=DB_FOLDER)

collection = client.get_collection(
    name="english_grammar"
)

print("Connected! Vectors:", collection.count(), file=sys.stderr)

for line in sys.stdin:
    try:
        request = json.loads(line)

        results = collection.query(
            query_embeddings=[request["embedding"]],
            n_results=5
        )

        print(json.dumps(results), flush=True)

    except Exception as error:
        print(json.dumps({"error": str(error)}), flush=True)
