from pypdf import PdfReader
import os

PDF_PATH = "data/sample.pdf"


def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)

    all_text = ""

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text:
            all_text += text + "\n"

        print(f"Processed page {page_number}")

    return all_text


if not os.path.exists(PDF_PATH):
    print(f"ERROR: PDF not found at {PDF_PATH}")
    print("Please put your PDF inside the data folder.")
    exit()


print("========================================")
print("         PDF TEXT EXTRACTION")
print("========================================")
print()

text = extract_text_from_pdf(PDF_PATH)

print()
print("----------------------------------------")
print("Extracted text")
print("----------------------------------------")
print()

print(text)

print()
print("----------------------------------------")
print(f"Total characters: {len(text)}")
print("----------------------------------------")
