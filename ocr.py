"""
Scanned-PDF OCR via the Gemini API.

A scanned PDF is a collection of page images with no text layer, so plain PDF
text extraction returns nothing. We send the PDF straight to Gemini, which runs
vision OCR over the pages and returns the recognised text. The dashboard calls
this when a user uploads a PDF instead of pasting text; the extracted text then
flows into the summarize() pipeline.
"""

import os

from . import gemini

# OCR can use a different model from the text pipeline if desired.
GEMINI_OCR_MODEL = os.environ.get("GEMINI_OCR_MODEL", gemini.GEMINI_MODEL)

_PROMPT = (
    "You are an OCR engine. Extract ALL readable text from this document exactly "
    "as it appears, preserving the original reading order. Output only the extracted "
    "plain text — no commentary, labels, or markdown. If there is no readable text, "
    "output nothing."
)


class OCRError(Exception):
    """Raised when text could not be extracted from an uploaded PDF."""


def extract_text_from_pdf(pdf_bytes: bytes, *, timeout: float = 120.0) -> str:
    """Return the text recognised by Gemini from a (possibly scanned) PDF.

    Raises OCRError with a user-friendly message on any failure.
    """
    if not pdf_bytes:
        raise OCRError("The uploaded PDF is empty.")

    try:
        text = gemini.generate(
            [gemini.text_part(_PROMPT), gemini.pdf_part(pdf_bytes)],
            model=GEMINI_OCR_MODEL,
            temperature=0.0,
            timeout=timeout,
        )
    except gemini.GeminiError as exc:
        raise OCRError(str(exc)) from exc

    if not text:
        raise OCRError("No readable text could be extracted from the PDF.")
    return text
