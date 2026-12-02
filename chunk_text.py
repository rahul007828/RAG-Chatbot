from pypdf import PdfReader
import os


PDF_PATH = "data/sample.pdf"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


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
print("           PDF CHUNKING")
print("========================================")
print()

print("Extracting PDF text...")

text = extract_text_from_pdf(PDF_PATH)

print(f"Total characters: {len(text)}")
print()

print("Creating chunks...")

chunks = create_chunks(
    text,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

print(f"Total chunks created: {len(chunks)}")
print()

print("----------------------------------------")
print("CHUNKS")
print("----------------------------------------")

for i, chunk in enumerate(chunks, start=1):

    print()
    print(f"Chunk #{i}")
    print("----------------------------------------")
    print(chunk)
    print("----------------------------------------")

print()
print("========================================")
print("Chunking completed.")
print("========================================")
