import os
import re
import shutil

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ========================================
# CONFIGURATION
# ========================================

PDF_PATH = "data/sample.pdf"

DATABASE_PATH = "./chroma_db"

COLLECTION_NAME = "pdf_documents"

MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE = 500

CHUNK_OVERLAP = 100


# ========================================
# EXTRACT PDF PAGES
# ========================================

def extract_pages_from_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    pages = []

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text()

        if text:

            pages.append(
                {
                    "page_number": page_number,
                    "text": text
                }
            )

    return pages


# ========================================
# CLEAN PDF TEXT
# ========================================

def clean_text(text):

    # Normalize whitespace

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ========================================
# SPLIT INTO SENTENCES
# ========================================

def split_into_sentences(text):

    text = clean_text(text)

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# ========================================
# CREATE PAGE-AWARE CHUNKS
# ========================================

def create_chunks(
    text,
    chunk_size,
    overlap
):

    sentences = split_into_sentences(
        text
    )

    chunks = []

    current_chunk = ""

    for sentence in sentences:

        # Try adding the next sentence

        if not current_chunk:

            candidate = sentence

        else:

            candidate = (
                current_chunk
                + " "
                + sentence
            )

        # If it fits, keep building

        if len(candidate) <= chunk_size:

            current_chunk = candidate

            continue

        # Save current chunk

        if current_chunk:

            chunks.append(
                current_chunk
            )

        # Create overlap

        overlap_text = ""

        if overlap > 0:

            overlap_text = (
                current_chunk[
                    -overlap:
                ]
            )

        # Start next chunk

        current_chunk = (
            overlap_text
            + " "
            + sentence
        ).strip()

    # Save final chunk

    if current_chunk:

        chunks.append(
            current_chunk
        )

    return chunks


# ========================================
# CHECK PDF
# ========================================

if not os.path.exists(
    PDF_PATH
):

    print()
    print(
        "ERROR: PDF not found."
    )

    print(
        f"Expected location: "
        f"{PDF_PATH}"
    )

    exit()


# ========================================
# START
# ========================================

print("========================================")
print("       RAG DOCUMENT INGESTION")
print("========================================")
print()


# ========================================
# STEP 1
# ========================================

print(
    "Step 1: Extracting PDF pages..."
)

pages = extract_pages_from_pdf(
    PDF_PATH
)

print(
    f"Pages extracted: "
    f"{len(pages)}"
)

print()


# ========================================
# STEP 2
# ========================================

print(
    "Step 2: Creating page-aware "
    "sentence chunks..."
)

all_chunks = []

all_metadata = []


for page in pages:

    page_number = (
        page["page_number"]
    )

    page_text = page["text"]

    page_chunks = create_chunks(
        page_text,
        CHUNK_SIZE,
        CHUNK_OVERLAP
    )

    for chunk in page_chunks:

        all_chunks.append(
            chunk
        )

        all_metadata.append(
            {
                "source":
                    os.path.basename(
                        PDF_PATH
                    ),

                "page":
                    page_number
            }
        )


print(
    f"Total chunks created: "
    f"{len(all_chunks)}"
)

print()


# ========================================
# SHOW SAMPLE CHUNKS
# ========================================

print(
    "Sample chunks:"
)

print()


for i in range(
    min(5, len(all_chunks))
):

    print(
        f"Chunk #{i + 1}"
    )

    print(
        f"Page: "
        f"{all_metadata[i]['page']}"
    )

    print(
        f"Characters: "
        f"{len(all_chunks[i])}"
    )

    print(
        all_chunks[i][:300]
    )

    print()

    print("----------------------------------------")


# ========================================
# STEP 3
# ========================================

print()

print(
    "Step 3: Loading embedding model..."
)

model = SentenceTransformer(
    MODEL_NAME
)

print(
    "Embedding model loaded."
)

print()


# ========================================
# STEP 4
# ========================================

print(
    "Step 4: Creating embeddings..."
)

embeddings = model.encode(
    all_chunks
).tolist()

print(
    "Embeddings created."
)

print()


# ========================================
# STEP 5
# ========================================

print(
    "Step 5: Resetting ChromaDB..."
)

if os.path.exists(
    DATABASE_PATH
):

    shutil.rmtree(
        DATABASE_PATH
    )

    print(
        "Old ChromaDB removed."
    )


client = chromadb.PersistentClient(
    path=DATABASE_PATH
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)

print(
    "New ChromaDB collection created."
)

print()


# ========================================
# STEP 6
# ========================================

print(
    "Step 6: Storing chunks..."
)

ids = [
    f"pdf_chunk_{i}"
    for i in range(
        len(all_chunks)
    )
]


collection.add(

    ids=ids,

    documents=all_chunks,

    embeddings=embeddings,

    metadatas=all_metadata
)


print(
    "Chunks stored successfully."
)

print()


# ========================================
# FINAL INFORMATION
# ========================================

print("========================================")
print("       INGESTION COMPLETED")
print("========================================")
print()

print(
    f"Collection: "
    f"{COLLECTION_NAME}"
)

print(
    f"Pages: "
    f"{len(pages)}"
)

print(
    f"Chunks: "
    f"{len(all_chunks)}"
)

print(
    f"Embedding model: "
    f"{MODEL_NAME}"
)

print(
    f"Embedding dimensions: "
    f"{len(embeddings[0])}"
)

print()

print(
    "Metadata:"
)

print(
    "- source"
)

print(
    "- page"
)

print()

print(
    "========================================"
)
