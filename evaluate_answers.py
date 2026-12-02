import os
import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


# ========================================
# CONFIGURATION
# ========================================

DATABASE_PATH = "./chroma_db"

COLLECTION_NAME = "pdf_documents"

MODEL_NAME = "all-MiniLM-L6-v2"

LLM_MODEL = "openai/gpt-oss-20b"

TOP_K = 3

MAX_DISTANCE = 1.1167


# ========================================
# LOAD GROQ
# ========================================

load_dotenv()

api_key = os.getenv(
    "GROQ_API_KEY"
)

if not api_key:

    print(
        "ERROR: GROQ_API_KEY not found."
    )

    exit()


client = Groq(
    api_key=api_key
)


# ========================================
# LOAD EMBEDDING MODEL
# ========================================

print(
    "Loading embedding model..."
)

embedding_model = (
    SentenceTransformer(
        MODEL_NAME
    )
)

print(
    "Embedding model loaded."
)

print()


# ========================================
# CONNECT TO CHROMADB
# ========================================

print(
    "Connecting to ChromaDB..."
)

chroma_client = (
    chromadb.PersistentClient(
        path=DATABASE_PATH
    )
)

collection = (
    chroma_client.get_collection(
        name=COLLECTION_NAME
    )
)

print(
    "Connected to ChromaDB."
)

print()


# ========================================
# TEST QUESTIONS
# ========================================

test_questions = [

    {
        "question":
        "What does the Microsoft Trust Code serve as a guide for?",

        "expected":
        "It serves as a guide to help make good decisions and navigate complex situations."
    },

    {
        "question":
        "What are the main principles of the Microsoft Trust Code?",

        "expected":
        "The Trust Code is based on enduring values that guide Microsoft to do business with integrity and win trust every day."
    },

    {
        "question":
        "What does the document say about responsible AI?",

        "expected":
        "The document says to develop and deploy responsible AI."
    }
]


# ========================================
# RETRIEVE
# ========================================

def retrieve(query):

    query_embedding = (
        embedding_model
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
# GENERATE ANSWER
# ========================================

def generate_answer(
    question,
    documents,
    metadatas
):

    context_parts = []

    for i in range(
        len(documents)
    ):

        context_parts.append(

            f"""
SOURCE {i + 1}

File:
{metadatas[i]["source"]}

Page:
{metadatas[i]["page"]}

Content:
{documents[i]}
"""
        )

    context = "\n".join(
        context_parts
    )

    prompt = f"""
You are a RAG assistant.

Answer the question using ONLY
the supplied context.

Do not use outside knowledge.

If the answer cannot be found
in the context, say:

"I could not find the answer
in the document."

Context:

{context}

Question:

{question}

Give a concise answer.
"""

    response = (
        client.chat.completions.create(

            model=LLM_MODEL,

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            max_completion_tokens=200,

            temperature=0.1
        )
    )

    return (
        response
        .choices[0]
        .message
        .content
    )


# ========================================
# EVALUATION
# ========================================

print()
print("========================================")
print("       RAG ANSWER EVALUATION")
print("========================================")
print()


for i, test in enumerate(
    test_questions,
    start=1
):

    question = (
        test["question"]
    )

    expected = (
        test["expected"]
    )

    print(
        f"TEST #{i}"
    )

    print(
        "----------------------------------------"
    )

    print(
        f"Question: {question}"
    )

    print()

    results = retrieve(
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

    best_distance = (
        distances[0]
    )

    print(
        f"Best retrieval distance: "
        f"{best_distance:.4f}"
    )

    if (
        best_distance
        > MAX_DISTANCE
    ):

        print()

        print(
            "Retrieval status:"
        )

        print(
            "NOT SUFFICIENTLY RELEVANT"
        )

        print()

        print(
            "Skipping generation."
        )

        print()

        continue

    answer = generate_answer(
        question,
        documents,
        metadatas
    )

    print()

    print(
        "Expected information:"
    )

    print(
        expected
    )

    print()

    print(
        "Generated answer:"
    )

    print(
        answer
    )

    print()

    print(
        "Sources:"
    )

    for j in range(
        len(documents)
    ):

        print(
            f"{j + 1}. "
            f"{metadatas[j]['source']} "
            f"- Page "
            f"{metadatas[j]['page']} "
            f""
            f"(distance "
            f"{distances[j]:.4f})"
        )

    print()

    print(
        "========================================"
    )


print()
print(
    "ANSWER EVALUATION COMPLETED"
)
print()
