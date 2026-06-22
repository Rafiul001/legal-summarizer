"""
Shared Gemini API client.

A single thin wrapper around the Gemini `generateContent` REST endpoint, used by
the text/PDF pipeline ([core/summarizer.py]). Keeping the HTTP details in one
place avoids duplicating the request/response handling.
"""

import base64
import os

import httpx

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# Default model for every Gemini call; override per-call or via this env var.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


class GeminiError(Exception):
    """Raised when a Gemini API call fails or returns no usable text."""


def text_part(text: str) -> dict:
    """A text content part."""
    return {"text": text}


def media_part(data: bytes, mime_type: str) -> dict:
    """An inline binary content part (PDF or image); Gemini OCRs it as needed."""
    return {
        "inline_data": {
            "mime_type": mime_type,
            "data": base64.b64encode(data).decode("ascii"),
        }
    }


def pdf_part(pdf_bytes: bytes) -> dict:
    """An inline PDF content part (Gemini runs OCR over scanned pages)."""
    return media_part(pdf_bytes, "application/pdf")


def generate(
    parts: list[dict],
    *,
    model: str | None = None,
    response_schema: dict | None = None,
    temperature: float = 0.2,
    timeout: float = 120.0,
) -> str:
    """Send `parts` to Gemini and return the model's text output.

    If `response_schema` is given, the model is asked for JSON matching it and
    the returned string is JSON. Raises GeminiError on any failure.
    """
    if not GEMINI_API_KEY:
        raise GeminiError("Gemini is not configured: GEMINI_API_KEY is missing.")

    generation_config: dict = {"temperature": temperature}
    if response_schema is not None:
        generation_config["responseMimeType"] = "application/json"
        generation_config["responseSchema"] = response_schema

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": generation_config,
    }

    url = _ENDPOINT.format(model=model or GEMINI_MODEL)
    try:
        resp = httpx.post(
            url, params={"key": GEMINI_API_KEY}, json=payload, timeout=timeout
        )
    except httpx.HTTPError as exc:
        raise GeminiError(f"Could not reach the Gemini service: {exc}") from exc

    if resp.status_code != 200:
        detail = ""
        try:
            detail = resp.json().get("error", {}).get("message", "")
        except Exception:
            pass
        raise GeminiError(
            f"Gemini service returned an error ({resp.status_code})."
            + (f" {detail}" if detail else "")
        )

    try:
        parts_out = resp.json()["candidates"][0]["content"]["parts"]
        return "".join(part.get("text", "") for part in parts_out).strip()
    except (KeyError, IndexError, ValueError):
        return ""
