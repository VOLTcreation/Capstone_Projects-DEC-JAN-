import pdfplumber
import re

def extract_text_from_pdf(pdf_path):
    """Fulfills Step 5: Extracts raw text from a PDF file using pdfplumber."""
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
    except Exception as e:
        print(f"Error reading PDF {pdf_path}: {e}")
    return text

def clean_text(text):
    """Fulfills Step 6: Preprocesses text by removing special characters and extra whitespace."""
    if not text:
        return ""
    # Convert to lowercase
    text = text.lower()
    # Remove everything except lowercase letters and spaces
    text = re.sub(r'[^a-z\s]', ' ', text)
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text