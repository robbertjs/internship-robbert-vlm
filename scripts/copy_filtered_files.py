"""
copy_filtered_files.py

Reads a list of filenames from a text file and copies matching files from a source directory
to a target directory. Used for manually filtering or isolating subsets of downloaded files.

Expected input: 'files_to_copy.txt' with lines like:
Uploading: 10.26434_chemrxiv-2021-abc123.pdf

Output: filtered files copied to 'target_dir'

NOTE: This was a one-off helper script used during initial dataset setup.
"""


import os
import shutil

# configuration
source_dir = '/Users/sierhuisr/Downloads/chem1'
target_dir = '/Users/sierhuisr/Downloads/test_chem_for_processing'
file_list_path = 'files_to_copy.txt'  # one filename per line

# make sure target folder exists
os.makedirs(target_dir, exist_ok=True)

# read filenames
with open(file_list_path, 'r') as f:
    filenames = [line.strip().split('Uploading: ')[-1] for line in f if line.strip()]

for filename in filenames:
    source_path = os.path.join(source_dir, filename)
    target_path = os.path.join(target_dir, filename)

    if os.path.exists(source_path):
        shutil.copy2(source_path, target_path)
        print(f"Copied: {filename}")
    else:
        print(f"not found: {filename}")

print("done.")
