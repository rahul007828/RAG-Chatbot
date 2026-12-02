from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import os


PDF_PATH = "data/sample.pdf"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

MODEL_NAME = "all-MiniLM-L6-v2"


def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    all_text = ""
    for page in reader.pages:
        text = page.extract_text()

        if text:
            all_text += text + "\n"

    return all_text


def create_chunks(text, chunk_size, overlap):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


if not os.path.exists(PDF_PATH):
    print("ERROR: PDF not found.")
    exit()


print("========================================")
print("       PDF EMBEDDING GENERATION")
print("========================================")
print()

# ----------------------------------------
# STEP 1: Extract text
# ----------------------------------------

print("Step 1: Extracting PDF text...")

text = extract_text_from_pdf(PDF_PATH)

print(f"Total characters: {len(text)}")
print()


# ----------------------------------------
# STEP 2: Create chunks
# ----------------------------------------

print("Step 2: Creating chunks...")

chunks = create_chunks(
    text,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

print(f"Total chunks: {len(chunks)}")
print()


# ----------------------------------------
# STEP 3: Load embedding model
# ----------------------------------------

print("Step 3: Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded.")
print()


# ----------------------------------------
# STEP 4: Generate embeddings
# ----------------------------------------

print("Step 4: Creating embeddings...")

embeddings = model.encode(chunks)

print("Embeddings created.")
print()


# ----------------------------------------
# STEP 5: Display information
# ----------------------------------------

print("========================================")
print("        EMBEDDING INFORMATION")
print("========================================")

print()

print(f"Number of chunks: {len(chunks)}")

print(
    f"Embedding dimensions: "
    f"{len(embeddings[0])}"
)

print()

for i in range(min(3, len(chunks))):

    print("----------------------------------------")
    print(f"Chunk #{i + 1}")

    print()
    print("Text:")
    print(chunks[i][:200])

    print()

    print("First 10 vector values:")

    print(embeddings[i][:10])

    print()


print("========================================")
print("Embedding generation completed.")
print("========================================")
