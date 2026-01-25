
import sys
import os

try:
    from pypdf import PdfReader
except ImportError:
    print("pypdf not installed")
    sys.exit(1)

def read_pdf(path):
    print(f"--- Reading {path} ---")
    try:
        reader = PdfReader(path)
        for i, page in enumerate(reader.pages):
            print(f"Page {i+1}:")
            print(page.extract_text())
            print("-" * 20)
    except Exception as e:
        print(f"Error reading {path}: {e}")
    print("\n" + "="*40 + "\n")

if __name__ == "__main__":
    base_path = "/Users/amar/Codes/NeuroTrack"
    pdf1 = os.path.join(base_path, "Neurotech - Neuroscience Track - 2026 Rice Datathon .pdf")
    pdf2 = os.path.join(base_path, "[Public] Dataset + Challenge Statement/64 Channel Layout.pdf")
    
    read_pdf(pdf1)
    read_pdf(pdf2)
