import re
from pypdf import PdfReader


PDF_PATH = "data/sample.pdf"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


# ========================================
# EXTRACT PDF TEXT
# ========================================

def extract_text_from_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    all_text = ""

    for page in reader.pages:

        text = page.extract_text()

        if text:

            all_text += text + "\n"

    return all_text


# ========================================
# SPLIT INTO SENTENCES
# ========================================

def split_into_sentences(text):

    # Normalize whitespace

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()


    # Basic sentence splitting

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
# CREATE SMART CHUNKS
# ========================================

def create_smart_chunks(
    text,
    chunk_size,
    overlap
):

    sentences = split_into_sentences(
        text
    )

    chunks = []

    current_chunk = ""

    previous_chunk_tail = ""


    for sentence in sentences:

        # --------------------------------
        # TRY ADDING SENTENCE
        # --------------------------------

        candidate = (
            current_chunk
            + " "
            + sentence
        ).strip()


        # --------------------------------
        # CHUNK STILL FITS
        # --------------------------------

        if len(candidate) <= chunk_size:

            current_chunk = candidate

            continue


        # --------------------------------
        # SAVE CURRENT CHUNK
        # --------------------------------

        if current_chunk:

            chunks.append(
                current_chunk
            )


        # --------------------------------
        # CREATE OVERLAP
        # --------------------------------

        if overlap > 0:

            previous_chunk_tail = (
                current_chunk[
                    -overlap:
                ]
            )

        else:

            previous_chunk_tail = ""


        # --------------------------------
        # START NEXT CHUNK
        # --------------------------------

        current_chunk = (
            previous_chunk_tail
            + " "
            + sentence
        ).strip()


    # ====================================
    # SAVE FINAL CHUNK
    # ====================================

    if current_chunk:

        chunks.append(
            current_chunk
        )


    return chunks


# ========================================
# MAIN
# ========================================

print("========================================")
print("        SMART CHUNKING TEST")
print("========================================")
print()

print(
    "Extracting PDF..."
)

text = extract_text_from_pdf(
    PDF_PATH
)

print(
    f"Total characters: "
    f"{len(text)}"
)

print()

print(
    "Creating sentence-aware chunks..."
)

chunks = create_smart_chunks(
    text,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

print(
    f"Total chunks: "
    f"{len(chunks)}"
)

print()

print("========================================")
print("             CHUNKS")
print("========================================")


for i, chunk in enumerate(
    chunks[:10],
    start=1
):

    print()

    print(
        f"Chunk #{i}"
    )

    print("----------------------------------------")

    print(chunk)

    print("----------------------------------------")


print()

print(
    "========================================"
)

print(
    "SMART CHUNKING TEST COMPLETED"
)

print(
    "========================================"
)