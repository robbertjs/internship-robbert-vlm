"""
eda_pdf_content_distributions.py

This script performs exploratory data analysis (EDA) on a folder of scientific PDFs
to analyze and visualize document-level content distributions. It includes:

1. Metadata extraction per PDF:
   - Page count, text length (in words), number of images, tables
   - Average image size (width, height), text density (words/page)
   - Average figure caption length (in words)

2. Section-level analysis:
   - Assigns figures and tables to common scientific section headers

3. Visualization:
   - Histograms for key statistics (page count, text length, images, tables, etc.)

Useful for understanding the diversity and complexity of the PDF dataset
and also for designing preprocessing or chunking strategies.
"""

import os
import pymupdf
import matplotlib.pyplot as plt
import numpy as np
import re
from collections import defaultdict

SECTION_HEADERS = [
    "METHOD", "METHODS AND MATERIALS", "MATERIALS AND METHODS",
    "DISCUSSION", "INTRODUCTION", "CONCLUSION", "RESULTS", "EXPERIMENTAL",
    "ANALYSIS", "FINDINGS", "IMPLEMENTATION", "OBSERVATIONS", "EVALUATION",
    "SUMMARY", "FUTURE WORK", "RESULTS AND DISCUSSION", "METHODS", "CONCLUSIONS", "METHODOLOGY"
]

folder_path = '/Users/sierhuisr/Downloads/Elsevier/pubmed_folder_zip/'

def analyze_pdfs():
    pdf_metadata = []
    pdf_files = [f for f in os.listdir(folder_path) if f.endswith('.pdf')]
    for pdf in pdf_files:
        pdf_path = os.path.join(folder_path, pdf)
        doc = pymupdf.open(pdf_path)
        num_pages = len(doc)
        text_length = sum(len(page.get_text().encode("utf-8")) for page in doc)
        num_images = sum(len(page.get_images(full=True)) for page in doc)
        num_tables = sum(1 for page in doc if "Table" in page.get_text())
        image_sizes = [(img[2], img[3]) for page in doc for img in page.get_images(full=True)]
        avg_image_size = np.mean(image_sizes, axis=0) if image_sizes else (0, 0)
        # Text density (words per page)
        text_densities = [len(page.get_text().split()) for page in doc]
        avg_text_density = np.mean(text_densities) if text_densities else 0
        # Figure captions
        figure_captions = [line for page in doc for line in page.get_text().split("\n") if "Figure" in line]
        avg_caption_length = np.mean([len(cap.split()) for cap in figure_captions]) if figure_captions else 0
        pdf_metadata.append({
            "filename": pdf,
            "pages": num_pages,
            "text_length": text_length,
            "images": num_images,
            "tables": num_tables,
            "avg_image_width": avg_image_size[0],
            "avg_image_height": avg_image_size[1],
            "avg_text_density": avg_text_density,
            "avg_caption_length": avg_caption_length})
    return pdf_metadata

def extract_sections_and_tables():
    """Extracts section headers and assigns tables/figures from multiple PDFs."""
    section_data = defaultdict(lambda: {"figures": 0, "tables": 0})
    lower_section_headers = [header.lower() for header in SECTION_HEADERS]
    
    pdf_files = [f for f in os.listdir(folder_path) if f.endswith('.pdf')]
    for pdf in pdf_files:
        pdf_path = os.path.join(folder_path, pdf)
        doc = pymupdf.open(pdf_path)
        
        for page in doc:
            text = page.get_text()
            lines = text.split("\n")  
            page_section = "UNKNOWN"  # default section if no header is found
            
            # check for section headers on this page
            for line in lines:
                line = line.strip()
                section_match = re.match(r"^(" + "|".join(lower_section_headers) + r")$", line, re.IGNORECASE)
                if section_match:
                    page_section = section_match.group(1).upper()  # Normalize case
            
            # detect Figures & Tables on this Page
            for line in lines:
                fig_match = re.search(r"\b(Figure|Fig|Fig.)\s*(\d+)", line, re.IGNORECASE)
                table_match = re.search(r"\bTable\s*(\d+)", line, re.IGNORECASE)

                if fig_match:
                    section_data[page_section]["figures"] += 1
                if table_match:
                    section_data[page_section]["tables"] += 1
    
    return section_data

# function to create visualizations
def plotting(pdf_metadata):
    pages = np.array([d["pages"] for d in pdf_metadata])
    text_lengths = np.array([d["text_length"] for d in pdf_metadata])
    images = np.array([d["images"] for d in pdf_metadata])
    tables = np.array([d["tables"] for d in pdf_metadata])
    avg_image_widths = np.array([d["avg_image_width"] for d in pdf_metadata])
    avg_image_heights = np.array([d["avg_image_height"] for d in pdf_metadata])
    text_densities = np.array([d["avg_text_density"] for d in pdf_metadata])
    #unique_fonts = np.array([d["num_unique_fonts"] for d in pdf_metadata])
    caption_lengths = np.array([d["avg_caption_length"] for d in pdf_metadata])

    plt.figure(figsize=(12, 12))

    plt.subplot(3, 3, 1)
    plt.hist(pages, bins=20, alpha=0.7)
    plt.xlabel("Number of Pages")
    plt.ylabel("Count")
    plt.title("Distribution of Page Counts")

    plt.subplot(3, 3, 2)
    plt.hist(text_lengths, bins=20, alpha=0.7, color="orange")
    plt.xlabel("Total Text Length")
    plt.ylabel("Count")
    plt.title("Distribution of Text Lengths")

    plt.subplot(3, 3, 3)
    plt.hist(images, bins=20, alpha=0.7, color="green")
    plt.xlabel("Number of Images")
    plt.ylabel("Count")
    plt.title("Distribution of Image Counts")

    plt.subplot(3, 3, 4)
    plt.hist(tables, bins=20, alpha=0.7, color="blue")
    plt.xlabel("Number of Tables")
    plt.ylabel("Count")
    plt.title("Distribution of Table Counts")

    plt.subplot(3, 3, 5)
    plt.hist(text_densities, bins=20, alpha=0.7, color="purple")
    plt.xlabel("Average Words per Page")
    plt.ylabel("Count")
    plt.title("Text Density Distribution")

    # plt.subplot(3, 3, 6)
    # plt.hist(unique_fonts, bins=20, alpha=0.7, color="brown")
    # plt.xlabel("Number of Unique Fonts")
    # plt.ylabel("Count")
    # plt.title("Distribution of Unique Fonts per PDF")

    plt.subplot(3, 3, 7)
    plt.hist(avg_image_widths, bins=20, alpha=0.7, color="red")
    plt.xlabel("Average Image Width")
    plt.ylabel("Count")
    plt.title("Distribution of Image Widths")

    plt.subplot(3, 3, 8)
    plt.hist(avg_image_heights, bins=20, alpha=0.7, color="cyan")
    plt.xlabel("Average Image Height")
    plt.ylabel("Count")
    plt.title("Distribution of Image Heights")

    plt.subplot(3, 3, 9)
    plt.hist(caption_lengths, bins=20, alpha=0.7, color="magenta")
    plt.xlabel("Average Caption Length")
    plt.ylabel("Count")
    plt.title("Distribution of Caption Lengths")

    plt.tight_layout()
    plt.show()
# def plotting(pdf_metadata):
#     pages = np.array([d["pages"] for d in pdf_metadata])
#     text_lengths = np.array([d["text_length"] for d in pdf_metadata])
#     images = np.array([d["images"] for d in pdf_metadata])
#     plt.figure(figsize=(12, 5))

#     plt.subplot(1, 3, 1)
#     plt.hist(pages, bins=20, alpha=0.7)
#     plt.xlabel("Number of Pages")
#     plt.ylabel("Count")
#     plt.title("Distribution of Page Counts")

#     plt.subplot(1, 3, 2)
#     plt.hist(text_lengths, bins=20, alpha=0.7, color="orange")
#     plt.xlabel("Total Text Length")
#     plt.ylabel("Count")
#     plt.title("Distribution of Text Lengths")

#     plt.subplot(1, 3, 3)
#     plt.hist(images, bins=20, alpha=0.7, color="green")
#     plt.xlabel("Number of Images")
#     plt.ylabel("Count")
#     plt.title("Distribution of Image Counts")

#     plt.tight_layout()
#     plt.show()

if __name__ == "__main__":
    section_data = extract_sections_and_tables()
    pdf_metadata = analyze_pdfs()
    plotting(pdf_metadata)
    # pdf_path = "11604_2023_Article_1499.pdf"
    # sections = extract_sections_and_tables(pdf_path)
    # # Print results
    # # for section, items in sections.items():
    # #     print(f"Section: {section} → {len(items)} tables/figures")

    # # Select page 3 (page numbers in PyMuPDF start at 0, so index 2 = page 3)
    # Test the function
    # pdf_path = "11604_2023_Article_1499.pdf"
    # sections = extract_sections_and_tables(pdf_path)

    # # Print results
    # for section, items in sections.items():
    #     print(f"Section: {section} → {len(items)} tables/figures")
    #     for item in items:
    #         print(f" {item}")




