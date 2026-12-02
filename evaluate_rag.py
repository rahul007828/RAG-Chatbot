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

print("========================================")
print("          RAG EVALUATION")
print("========================================")
print()

print("Loading embedding model...")

model = SentenceTransformer(
    MODEL_NAME
)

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

print(
    f"Documents in database: "
    f"{collection.count()}"
)

print()


# ========================================
# SEARCH FUNCTION
# ========================================

def search(query):

    query_embedding = (
        model
        .encode(query)
        .tolist()
    )

    results = collection.query(
        query_embeddings=[
            query_embedding
        ],
        n_results=TOP_K
    )

    return results


# ========================================
# TEST QUESTIONS
# ========================================

test_questions = [

    {
        "question":
        "What does the Microsoft Trust Code serve as a guide for?",

        "type":
        "relevant"
    },

    {
        "question":
        "What are the main principles of the Microsoft Trust Code?",

        "type":
        "relevant"
    },

    {
        "question":
        "What does the document say about responsible AI?",

        "type":
        "relevant"
    },

    {
        "question":
        "What is the capital of Australia?",

        "type":
        "irrelevant"
    },

    {
        "question":
        "Who was the first person on Mars?",

        "type":
        "irrelevant"
    },

    {
        "question":
        "What is the meaning of life?",

        "type":
        "irrelevant"
    }
]


# ========================================
# EVALUATION
# ========================================

relevant_distances = []

irrelevant_distances = []


for i, test in enumerate(
    test_questions,
    start=1
):

    question = test["question"]

    question_type = test["type"]

    print()
    print("========================================")

    print(
        f"TEST #{i}"
    )

    print("========================================")

    print()

    print(
        f"Question: {question}"
    )

    print(
        f"Type: {question_type}"
    )

    print()

    results = search(
        question
    )

    documents = (
        results["documents"][0]
    )

    distances = (
        results["distances"][0]
    )

    metadatas = (
        results["metadatas"][0]
    )

    print(
        "Retrieved results:"
    )

    print()

    for rank in range(
        len(documents)
    ):

        print(
            f"Result #{rank + 1}"
        )

        print(
            f"Distance: "
            f"{distances[rank]:.4f}"
        )

        print(
            f"Source: "
            f"{metadatas[rank]['source']}"
        )

        print(
            f"Page: "
            f"{metadatas[rank]['page']}"
        )

        print(
            "Text:"
        )

        print(
            documents[rank][:300]
        )

        print()

        print("----------------------------------------")

    best_distance = distances[0]

    if question_type == "relevant":

        relevant_distances.append(
            best_distance
        )

    else:

        irrelevant_distances.append(
            best_distance
        )


# ========================================
# ANALYSIS
# ========================================

print()
print()
print("========================================")
print("          DISTANCE ANALYSIS")
print("========================================")


print()
print(
    "Relevant query distances:"
)

for distance in relevant_distances:

    print(
        f"- {distance:.4f}"
    )


print()
print(
    "Irrelevant query distances:"
)

for distance in irrelevant_distances:

    print(
        f"- {distance:.4f}"
    )


# ========================================
# CALCULATE RANGES
# ========================================

if relevant_distances:

    best_relevant = min(
        relevant_distances
    )

    worst_relevant = max(
        relevant_distances
    )

else:

    best_relevant = None
    worst_relevant = None


if irrelevant_distances:

    best_irrelevant = min(
        irrelevant_distances
    )

    worst_irrelevant = max(
        irrelevant_distances
    )

else:

    best_irrelevant = None
    worst_irrelevant = None


print()
print(
    "----------------------------------------"
)

print(
    "Comparison"
)

print(
    "----------------------------------------"
)

if best_relevant is not None:

    print(
        f"Best relevant distance: "
        f"{best_relevant:.4f}"
    )

    print(
        f"Worst relevant distance: "
        f"{worst_relevant:.4f}"
    )


if best_irrelevant is not None:

    print(
        f"Best irrelevant distance: "
        f"{best_irrelevant:.4f}"
    )

    print(
        f"Worst irrelevant distance: "
        f"{worst_irrelevant:.4f}"
    )


# ========================================
# THRESHOLD ANALYSIS
# ========================================

if (
    worst_relevant is not None
    and best_irrelevant is not None
):

    if (
        worst_relevant
        < best_irrelevant
    ):

        possible_threshold = (
            worst_relevant
            + best_irrelevant
        ) / 2

        print()
        print(
            "GOOD SEPARATION FOUND"
        )

        print(
            f"Possible threshold: "
            f"{possible_threshold:.4f}"
        )

        print()
        print(
            "This threshold is only a "
            "starting point."
        )

    else:

        print()
        print(
            "OVERLAP FOUND"
        )

        print(
            "Relevant and irrelevant "
            "queries have overlapping "
            "distances."
        )

        print(
            "More evaluation is needed."
        )


# ========================================
# COMPLETE
# ========================================

print()
print("========================================")
print("       EVALUATION COMPLETED")
print("========================================")
