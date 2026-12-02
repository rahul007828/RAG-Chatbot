import chromadb
from sentence_transformers import SentenceTransformer


# ========================================
# CONFIGURATION
# ========================================

DATABASE_PATH = "./chroma_db"

COLLECTION_NAME = "pdf_documents"

MODEL_NAME = "all-MiniLM-L6-v2"

TOP_K = 3


# ========================================
# LOAD EMBEDDING MODEL
# ========================================

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded.")

print()


# ========================================
# CONNECT TO CHROMADB
# ========================================

print("Connecting to ChromaDB...")

client = chromadb.PersistentClient(
    path=DATABASE_PATH
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print("Connected to ChromaDB.")

print()

print("Documents in database:", collection.count())

print()


# ========================================
# SEARCH FUNCTION
# ========================================

def search_documents(query, top_k=3):

    # Convert user question into embedding
    query_embedding = model.encode(query).tolist()

    # Search ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results


# ========================================
# INTERACTIVE SEARCH
# ========================================

print("========================================")
print("           PDF RETRIEVAL")
print("========================================")

print()

print("Ask questions about your PDF.")

print("Type 'exit' to stop.")

print()


while True:

    query = input("Question: ")

    if query.lower() == "exit":

        print()
        print("Goodbye!")

        break

    if not query.strip():

        print("Please enter a question.")

        continue

    results = search_documents(
        query,
        TOP_K
    )

    documents = results["documents"][0]

    distances = results["distances"][0]

    print()

    print("----------------------------------------")
    print("Retrieved chunks")
    print("----------------------------------------")

    for i in range(len(documents)):

        print()

        print(f"Result #{i + 1}")

        print(f"Distance: {distances[i]:.4f}")

        print()

        print("Text:")

        print(documents[i])

    print()

    print("----------------------------------------")
