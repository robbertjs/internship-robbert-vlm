"""
extract_fulltext_pymupdf.py

Extracts raw full-page text from a PDF using PyMuPDF and saves it to a .txt file with page breaks.
Primarily used for debugging or inspecting full document content before chunking.
"""

import pymupdf

# path to test pdf
pdf_path = "testing_locally_chem.pdf"
output_path = "full_text.txt"

# open and extract
doc = pymupdf.open(pdf_path)

with open(output_path, "w", encoding="utf-8") as out_file:
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text()
        out_file.write(f"--- Page {page_num} ---\n")
        out_file.write(text + "\n")

doc.close()

print(f"full text saved to {output_path}")