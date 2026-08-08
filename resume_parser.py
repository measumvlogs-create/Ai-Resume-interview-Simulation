"""
resume_parser.py
-----------------
Extracts raw text from an uploaded resume (PDF). Tries pdfplumber first
(better layout handling), falls back to PyPDF2 if pdfplumber fails or
isn't available.
"""

import os

ALLOWED_EXTENSIONS = {"pdf", "txt"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text_from_pdf(filepath):
    text = ""

    # Try pdfplumber first
    try:
        import pdfplumber
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text += page_text + "\n"
        if text.strip():
            return text.strip()
    except Exception:
        pass

    # Fallback to PyPDF2
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(filepath)
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
    except Exception as exc:
        raise RuntimeError(f"Failed to extract text from PDF: {exc}") from exc

    return text.strip()


def parse_resume(filepath):
    """
    Returns the extracted resume text for any supported file type.
    Raises ValueError for unsupported/empty resumes.
    """
    ext = filepath.rsplit(".", 1)[1].lower()

    if ext == "txt":
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    elif ext == "pdf":
        text = extract_text_from_pdf(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    if not text or not text.strip():
        raise ValueError(
            "Could not extract any text from the resume. "
            "The PDF may be a scanned image without a text layer."
        )

    return text.strip()
