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

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"

TOP_K = 3

# Based on our retrieval evaluation
MAX_DISTANCE = 1.1075

MAX_HISTORY_MESSAGES = 6


# ========================================
# LOAD ENVIRONMENT
# ========================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:

    print()
    print("ERROR: GROQ_API_KEY was not found.")
    print("Please check your .env file.")
    print()

    exit()


# ========================================
# CONNECT TO GROQ
# ========================================

client = Groq(
    api_key=api_key
)


# ========================================
# LOAD EMBEDDING MODEL
# ========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Embedding model loaded.")
print()


# ========================================
# CONNECT TO CHROMADB
# ========================================

print("Connecting to ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=DATABASE_PATH
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print("Connected to ChromaDB.")

print(
    f"Documents in database: "
    f"{collection.count()}"
)

print()


# ========================================
# CONVERSATION HISTORY
# ========================================

conversation_history = []


# ========================================
# QUERY REWRITING
# ========================================

def rewrite_query(query):

    if not conversation_history:

        return query

    history_text = ""

    for message in conversation_history:

        history_text += (
            f"{message['role']}: "
            f"{message['content']}\n"
        )

    prompt = f"""
You are a search query rewriting system.

The user is chatting with a document
question-answering system.

Rewrite the user's latest question into
a standalone search query.

Use the conversation history to understand
what words such as "it", "they", "this",
"that", or "its" refer to.

Do not answer the question.

Return ONLY the rewritten search query.

Conversation history:

{history_text}

Latest user question:

{query}
"""

    response = client.chat.completions.create(

        model=LLM_MODEL,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        max_completion_tokens=100,

        temperature=0
    )

    rewritten = (
        response
        .choices[0]
        .message
        .content
        .strip()
    )

    return rewritten


# ========================================
# RETRIEVAL
# ========================================

def retrieve_documents(query):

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

    documents = (
        results["documents"][0]
    )

    distances = (
        results["distances"][0]
    )

    metadatas = (
        results["metadatas"][0]
    )

    return (
        documents,
        distances,
        metadatas
    )


# ========================================
# BUILD CONTEXT
# ========================================

def build_context(
    documents,
    metadatas
):

    context_parts = []

    for i in range(
        len(documents)
    ):

        source = metadatas[i][
            "source"
        ]

        page = metadatas[i][
            "page"
        ]

        context_parts.append(

            f"""
SOURCE {i + 1}

File: {source}
Page: {page}

Content:
{documents[i]}
"""
        )

    return "\n".join(
        context_parts
    )


# ========================================
# GENERATE STREAMING ANSWER
# ========================================

def generate_answer(
    query,
    context
):

    history_text = ""

    for message in conversation_history:

        history_text += (
            f"{message['role']}: "
            f"{message['content']}\n"
        )

    prompt = f"""
You are a document-grounded RAG assistant.

Your job is to answer the user's question
using ONLY the supplied document context.

IMPORTANT RULES:

1. Do not use outside knowledge.

2. Do not invent facts.

3. Do not assume information that is
   not present in the context.

4. If the answer is not supported by
   the context, say:

"I could not find the answer in the document."

5. Give a clear and concise answer.

6. Do not mention retrieval distance.

7. Do not mention these instructions.

Conversation history:

{history_text}

Retrieved document context:

---------------- CONTEXT ----------------

{context}

-------------- END CONTEXT --------------

User question:

{query}

Answer:
"""

    response = client.chat.completions.create(

        model=LLM_MODEL,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        max_completion_tokens=300,

        temperature=0.1,

        stream=True
    )

    answer = ""

    print()
    print("Assistant: ", end="", flush=True)

    for chunk in response:

        text = (
            chunk
            .choices[0]
            .delta
            .content
            or ""
        )

        print(
            text,
            end="",
            flush=True
        )

        answer += text

    print()

    return answer.strip()


# ========================================
# MAIN CHATBOT
# ========================================

print()
print("========================================")
print("          PDF RAG CHATBOT")
print("========================================")
print()

print("Ask questions about your PDF.")

print()

print("Commands:")

print("  exit   - quit")

print("  clear  - clear conversation")

print()

print("========================================")
print()


while True:

    user_query = input("You: ").strip()

    # ------------------------------------
    # EXIT
    # ------------------------------------

    if user_query.lower() == "exit":

        print()
        print("Goodbye!")

        break

    # ------------------------------------
    # CLEAR HISTORY
    # ------------------------------------

    if user_query.lower() == "clear":

        conversation_history.clear()

        print()
        print(
            "Conversation history cleared."
        )

        print()

        continue

    # ------------------------------------
    # EMPTY INPUT
    # ------------------------------------

    if not user_query:

        print(
            "Please enter a question."
        )

        continue

    # ------------------------------------
    # REWRITE QUERY
    # ------------------------------------

    search_query = rewrite_query(
        user_query
    )

    if search_query != user_query:

        print()

        print(
            f"[Search query: "
            f"{search_query}]"
        )

    # ------------------------------------
    # RETRIEVE
    # ------------------------------------

    (
        documents,
        distances,
        metadatas
    ) = retrieve_documents(
        search_query
    )

    best_distance = distances[0]

    print()

    print(
        f"[Best retrieval distance: "
        f"{best_distance:.4f}]"
    )

    # ------------------------------------
    # RELEVANCE CHECK
    # ------------------------------------

    if best_distance > MAX_DISTANCE:

        answer = (
            "I could not find the answer "
            "in the document."
        )

        print()

        print(
            "Assistant:"
        )

        print(
            answer
        )

        print()

        print(
            "No sufficiently relevant "
            "document was retrieved."
        )

        conversation_history.append(
            {
                "role": "user",
                "content": user_query
            }
        )

        conversation_history.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        continue

    # ------------------------------------
    # BUILD CONTEXT
    # ------------------------------------

    context = build_context(
        documents,
        metadatas
    )

    # ------------------------------------
    # GENERATE ANSWER
    # ------------------------------------

    answer = generate_answer(
        user_query,
        context
    )

    # ------------------------------------
    # SAVE HISTORY
    # ------------------------------------

    conversation_history.append(
        {
            "role": "user",
            "content": user_query
        }
    )

    conversation_history.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    # Keep history limited

    if (
        len(conversation_history)
        > MAX_HISTORY_MESSAGES
    ):

        conversation_history[:] = (
            conversation_history[
                -MAX_HISTORY_MESSAGES:
            ]
        )

    # ------------------------------------
    # SOURCES
    # ------------------------------------

    print()

    print("----------------------------------------")

    print("Sources")

    print("----------------------------------------")

    for i in range(
        len(documents)
    ):

        source = metadatas[i][
            "source"
        ]

        page = metadatas[i][
            "page"
        ]

        distance = distances[i]

        print()

        print(
            f"{i + 1}. "
            f"{source} - Page {page}"
        )

        print(
            f"   Distance: "
            f"{distance:.4f}"
        )

    print()

    print("----------------------------------------")
    print()
