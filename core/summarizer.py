"""
Legal text processing pipeline (Gemini).

A single Gemini API call runs all three stages:

    Stage 1 — Summarization  : English → English summary
    Stage 2 — Translation    : English → Bengali
    Stage 3 — Simplification : Bengali → simplified, plain-language Bengali

Plain text or a PDF (read directly by Gemini, including scanned pages) can be
submitted; the HTTP details live in [core/gemini.py].
"""

import json

# Inputs shorter than this (in words) skip the English-summary stage — there is
# nothing meaningful to compress; the text is translated directly.
SUMMARY_MIN_WORDS = 40


class PipelineError(Exception):
    """Raised when the summarize/translate pipeline fails."""


_SUMMARY_FIELD = (
    "- \"summary\": a concise English summary (2–4 sentences) capturing the key "
    "obligations, rights, penalties, and conditions. If the document is only a "
    "sentence or two, leave it as an empty string.\n"
)
_TRANSLATION_FIELD = (
    "- \"translation\": an accurate, fluent Bengali (বাংলা) translation of the "
    "summary if one was written, otherwise of the full text.\n"
)
_SIMPLIFIED_FIELD = (
    "- \"simplified\": a plain-language Bengali version of that translation that an "
    "ordinary person with no legal training can easily understand; avoid legal jargon.\n"
)


def _gemini_process(
    text: str = "",
    file_bytes: bytes | None = None,
    mime_type: str | None = None,
) -> dict:
    """Run the pipeline via Gemini from either plain text or a file (read directly).

    A file may be a PDF or an image (e.g. a photo of a document); Gemini OCRs it.
    Returns a dict with a "source_text" key holding the document's text (the input
    text, or — for a file — Gemini's transcription) plus the pipeline results.
    """
    from . import gemini

    is_file = file_bytes is not None

    properties = {
        "summary": {"type": "STRING"},
        "translation": {"type": "STRING"},
        "simplified": {"type": "STRING"},
    }
    required = ["translation", "simplified"]

    if is_file:
        # Gemini reads the file directly (incl. scanned PDFs and photos via its own
        # OCR) and also returns the transcribed text so we can store/display it.
        properties = {"source_text": {"type": "STRING"}, **properties}
        required = ["source_text", *required]
        source_field = (
            "- \"source_text\": the full text of the document, transcribed verbatim "
            "in the original reading order.\n"
        )
        intro = (
            "A legal document is attached (it may be a scanned PDF or a photo). "
            "Read it, then"
        )
        extra_parts = [gemini.media_part(file_bytes, mime_type or "application/pdf")]
        want_summary = True  # length unknown up front; let the summary rule decide
    else:
        source_field = ""
        intro = "Read the English legal text below, then"
        extra_parts = []
        want_summary = len(text.split()) >= SUMMARY_MIN_WORDS

    summary_field = (
        _SUMMARY_FIELD
        if want_summary
        else "- \"summary\": leave as an empty string — the text is too short to summarize.\n"
    )

    prompt = (
        "You are a legal-document assistant for Bangladeshi legal texts. "
        f"{intro} return a JSON object with these fields:\n"
        + source_field
        + summary_field
        + _TRANSLATION_FIELD
        + _SIMPLIFIED_FIELD
    )
    if not is_file:
        prompt += f"\nTEXT:\n{text}"

    schema = {"type": "OBJECT", "properties": properties, "required": required}

    try:
        raw = gemini.generate(
            [gemini.text_part(prompt), *extra_parts],
            response_schema=schema,
            temperature=0.2,
        )
    except gemini.GeminiError as exc:
        raise PipelineError(str(exc)) from exc

    try:
        data = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise PipelineError("The summarization service returned an unexpected response.") from exc

    summary = (data.get("summary") or "").strip()
    translation = (data.get("translation") or "").strip()
    simplified = (data.get("simplified") or "").strip()
    source_text = (data.get("source_text") or "").strip() if is_file else text

    if not translation:
        raise PipelineError("The summarization service returned no translation.")
    if is_file and not source_text:
        raise PipelineError("No readable text could be extracted from the file.")

    return {
        "source_text": source_text,
        "summary": summary if (want_summary and summary) else None,
        "translation": translation,
        "simplified": simplified or None,
    }


def summarize(
    text: str = "",
    *,
    file_bytes: bytes | None = None,
    mime_type: str | None = None,
) -> dict:
    """Entry point called from views.py.

    Accepts plain `text`, or a file (PDF or image) via `file_bytes` + `mime_type`
    (passed straight to Gemini — no separate OCR step). Returns
    {"source_text": <str>, "summary": <EN | None>, "translation": <BN>, "simplified": <BN | None>}.
    """
    if file_bytes is not None:
        if not file_bytes:
            raise PipelineError("The uploaded file is empty.")
        return _gemini_process(file_bytes=file_bytes, mime_type=mime_type)

    text = (text or "").strip()
    if not text:
        raise PipelineError("There is no text to summarize.")
    return _gemini_process(text=text)
