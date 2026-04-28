import json
import os
import re
from typing import List

from src.ocr.engine import OCRResult

_SYSTEM_PROMPT = """\
You are an invoice data extraction assistant. Given raw OCR text from an invoice image, \
extract exactly three fields and return ONLY a valid JSON object — no markdown, no explanation.

JSON schema:
{
  "vendor": "<seller/vendor company name, or empty string>",
  "date":   "<invoice date as YYYY-MM-DD, or empty string>",
  "total_price": "<final total as decimal string e.g. 1234.56, no currency symbol, or empty string>"
}"""


def _parse_json(text: str) -> dict:
    empty = {"vendor": "", "date": "", "total_price": ""}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r'\{.*?\}', text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
    return empty


class LLMExtractor:
    """Invoice field extractor using Google Gemini via google-genai SDK."""

    def __init__(self, model: str = "gemini-2.0-flash"):
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai
            from google.genai import types
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError("GEMINI_API_KEY environment variable not set")
            self._client = genai.Client(api_key=api_key)
            self._config = types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
            )
        return self._client

    def extract(self, results: List[OCRResult]) -> dict:
        return self.extract_from_text("\n".join(r.text for r in results))

    def extract_from_text(self, raw_text: str) -> dict:
        from google.genai import types
        client = self._get_client()
        response = client.models.generate_content(
            model=self.model,
            contents=f"Extract invoice fields from this OCR text:\n\n{raw_text}",
            config=self._config,
        )
        return _parse_json(response.text.strip())
