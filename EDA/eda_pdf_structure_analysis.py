"""
eda_pdf_structure_analysis.py

This script performs exploratory data analysis (EDA) on a folder of scientific PDFs
(PubMed or ChemRxiv). It includes:

1. Document-level metadata extraction:
   - Number of pages, images, tables, schemes, text length, image sizes

2. Section-based analysis:
   - Detects common scientific sections (e.g., Methods, Results)
   - Aggregates counts of Figures, Tables, and Schemes per section
   - Plots a stacked bar chart of element distribution across sections

3. Optional histogram plots (commented out) for deeper analysis of:
   - Page count, image count, table count, image size, text density

Useful for understanding dataset characteristics and for designing chunking strategies.
"""

import os
import pymupdf
import numpy as np
import re
from collections import defaultdict
import matplotlib.pyplot as plt

# list of common section headers in scientific papers
SECTION_HEADERS = [
    "METHOD", "METHODS AND MATERIALS", "MATERIALS AND METHODS",
    "DISCUSSION", "INTRODUCTION", "CONCLUSION", "RESULTS", "EXPERIMENTAL",
    "ANALYSIS", "FINDINGS", "IMPLEMENTATION", "OBSERVATIONS", "EVALUATION",
    "SUMMARY", "FUTURE WORK", "RESULTS AND DISCUSSION", "METHODS", "CONCLUSIONS", "METHODOLOGY"
]

# folder where PDFs are stored
#folder_path = '/Users/sierhuisr/Downloads/Elsevier/chem_folder_zip/'
folder_path = '/Users/sierhuisr/Downloads/Elsevier/pubmed_folder_old/'

def analyze_pdfs():
    """Analyzes PDFs to extract metadata like text length, image count, table count, and scheme count."""
    pdf_metadata = []
    pdf_files = [f for f in os.listdir(folder_path) if f.endswith('.pdf')]

    if not pdf_files:
        print("No PDFs found in the folder.")
        exit()

    for pdf in pdf_files:
        pdf_path = os.path.join(folder_path, pdf)
        doc = pymupdf.open(pdf_path)
        num_pages = len(doc)

        # Extract text length (total number of bytes)
        text_length = sum(len(page.get_text().split()) for page in doc)  # Count words instead of bytes

        #text_length = sum(len(page.get_text().encode("utf-8")) for page in doc)

        # Count images (includes figures, schemes, and other embedded images)
        num_images = sum(len(page.get_images(full=True)) for page in doc)

        # Count tables (heuristic: check if "Table" appears in text)
        num_tables = sum(1 for page in doc if "Table" in page.get_text())

        # Count schemes (heuristic: check if "Scheme" appears in text)
        num_schemes = sum(1 for page in doc if "Scheme" in page.get_text())

        # Collect image dimensions (width, height)
        image_sizes = [(img[2], img[3]) for page in doc for img in page.get_images(full=True)]
        avg_image_size = np.mean(image_sizes, axis=0) if image_sizes else (0, 0)

        # Compute average text density (words per page)
        text_densities = [len(page.get_text().split()) for page in doc]
        avg_text_density = np.mean(text_densities) if text_densities else 0

        pdf_metadata.append({
            "filename": pdf,
            "pages": num_pages,
            "text_length": text_length,
            "images": num_images,
            "tables": num_tables,
            "schemes": num_schemes,
            "avg_image_width": avg_image_size[0],
            "avg_image_height": avg_image_size[1],
            "avg_text_density": avg_text_density
        })

    return pdf_metadata


def extract_sections_and_tables():
    """Extracts section headers and assigns tables/figures/schemes to their respective sections."""
    section_data = defaultdict(lambda: {"figures": 0, "tables": 0, "schemes": 0})
    lower_section_headers = [header.lower() for header in SECTION_HEADERS]

    pdf_files = [f for f in os.listdir(folder_path) if f.endswith('.pdf')]

    if not pdf_files:
        print("No PDFs found in the folder.")
        exit()

    for pdf in pdf_files:
        pdf_path = os.path.join(folder_path, pdf)
        doc = pymupdf.open(pdf_path)

        for page in doc:
            text = page.get_text()
            lines = text.split("\n")  
            page_section = "UNKNOWN"  # Default section if no header is found

            # Check for section headers on this page
            for line in lines:
                line = line.strip()
                section_match = re.match(r"^(" + "|".join(lower_section_headers) + r")$", line, re.IGNORECASE)
                if section_match:
                    page_section = section_match.group(1).upper()  # Normalize case
                    print(f"Found section: {page_section}")  # Debugging output

            # Detect Figures, Tables, and Schemes on this Page
            for line in lines:
                fig_match = re.search(r"\b(Figure|Fig|Fig.)\s*(\d+)", line, re.IGNORECASE)
                table_match = re.search(r"\bTable\s*(\d+)", line, re.IGNORECASE)
                scheme_match = re.search(r"\bScheme\s*(\d+)", line, re.IGNORECASE)

                if fig_match:
                    section_data[page_section]["figures"] += 1
                if table_match:
                    section_data[page_section]["tables"] += 1
                if scheme_match:
                    section_data[page_section]["schemes"] += 1 

    return section_data

def plot_stacked_bar_chart(section_data, folder_path):
    """Creates a stylish stacked bar chart for Figures, Tables, and optionally Schemes across Sections."""

    # Remove "UNKNOWN"
    if "UNKNOWN" in section_data:
        del section_data["UNKNOWN"]

    sections = list(section_data.keys())

    # Detect dataset type based on folder path
    is_pubmed = "pubmed" in folder_path.lower()
    is_chem = "chem" in folder_path.lower()

    if is_chem:
        num_figures = [section_data[sec]["figures"] + section_data[sec]["schemes"] for sec in sections]
        num_schemes = [section_data[sec]["schemes"] for sec in sections]
        scheme_label = "Figures"
    else:
        num_figures = [section_data[sec]["figures"] for sec in sections]
        num_schemes = None
        scheme_label = "Figures"

    num_tables = [section_data[sec]["tables"] for sec in sections]

    x = np.arange(len(sections))  # Section indices

    # use better color scheme
    colors = {
        "figures": "#4E79A7",  # Soft Blue
        "tables": "#F28E2B",   # Orange
        "schemes": "#76B7B2"   # Teal
    }

    plt.figure(figsize=(12, 6))

    # plot figures and tables
    plt.bar(x, num_figures, label=scheme_label, color=colors["figures"], alpha=0.9)
    plt.bar(x, num_tables, label="Tables", color=colors["tables"], alpha=0.9, bottom=num_figures)

    # Only plot schemes if it's ChemRxiv
    if is_chem:
        plt.bar(x, num_schemes, label="Schemes", color=colors["schemes"], alpha=0.9, bottom=np.array(num_figures) + np.array(num_tables))

    # style
    plt.xticks(x, sections, rotation=45, ha="right", fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel("Sections", fontsize=12, fontweight="bold")
    plt.ylabel("Count", fontsize=12, fontweight="bold")

    # adjust title based on dataset
    if is_chem:
        plt.title("Distribution of Figures, Tables, and Schemes Across Sections", fontsize=14, fontweight="bold")
    else:
        plt.title("Distribution of Figures and Tables Across Sections", fontsize=14, fontweight="bold")

    plt.legend(frameon=False, fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()

def plot_histogram(data, xlabel, title, color):
    """Creates a styled histogram for numerical data."""
    plt.figure(figsize=(8, 5))
    plt.hist(data, bins=20, alpha=0.85, color=color, edgecolor="black")
    
    plt.xlabel(xlabel, fontsize=12, fontweight="bold")
    plt.ylabel("Count", fontsize=12, fontweight="bold")
    plt.title(title, fontsize=14, fontweight="bold")
    
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":

    # # analyze the PDFs
    # pdf_metadata = analyze_pdfs()

    # # convert extracted data into arrays for plotting
    # pages = np.array([d["pages"] for d in pdf_metadata])
    # text_lengths = np.array([d["text_length"] for d in pdf_metadata])
    # images = np.array([d["images"] for d in pdf_metadata])
    # tables = np.array([d["tables"] for d in pdf_metadata])
    # text_densities = np.array([d["avg_text_density"] for d in pdf_metadata])
    # avg_image_widths = np.array([d["avg_image_width"] for d in pdf_metadata])
    # avg_image_heights = np.array([d["avg_image_height"] for d in pdf_metadata])

    # # plot relevant distributions with a clean style
    # plot_histogram(pages, "Number of Pages", "Distribution of Page Counts", "#4E79A7")  # Blue
    # plot_histogram(text_lengths, "Total Text Length", "Distribution of Text Lengths", "#F28E2B")  # Orange
    # plot_histogram(images, "Number of Images", "Distribution of Image Counts", "#76B7B2")  # Teal
    # plot_histogram(tables, "Number of Tables", "Distribution of Table Counts", "#E15759")  # Red
    # plot_histogram(text_densities, "Words per Page", "Text Density Distribution", "#9C755F")  # Brown
    # plot_histogram(avg_image_widths, "Average Image Width (px)", "Distribution of Image Widths", "#D37295")  # Pink
    # plot_histogram(avg_image_heights, "Average Image Height (px)", "Distribution of Image Heights", "#86BCB6")  # Light Blue

    section_data = extract_sections_and_tables()

    # Print extracted section data for debugging
    print("\n=== Extracted Section Data (Without UNKNOWN) ===")
    for section, counts in section_data.items():
        print(f"{section}: Figures={counts['figures']}, Tables={counts['tables']}, Schemes={counts['schemes']}")

    # Plot with Schemes as Separate
    plot_stacked_bar_chart(section_data, folder_path)

    # Plot with Schemes Merged into Figures
    plot_stacked_bar_chart(section_data, folder_path)


