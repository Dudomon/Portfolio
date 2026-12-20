"""Gemini on Vertex AI reads the PDF directly (no OCR step) and returns a RateConfirmation."""

from __future__ import annotations

import os
from dataclasses import dataclass

from pydantic import ValidationError

from docpipe.schemas import RateConfirmation

PROMPT = """Extract the rate confirmation in this PDF.
Copy values exactly as printed. Amounts are US dollars as numbers. Dates are YYYY-MM-DD.
Equipment must be one of: dry van, reefer, flatbed, step deck, power only.
carrier_mc is digits only. If fuel surcharge is not listed use 0; if there are no
accessorial charges use an empty list. total_usd is the total printed on the document,
even if it does not match the sum of the charges."""


class PermanentError(Exception):
    """The document cannot be processed by retrying (bad file, unparseable output)."""


@dataclass
class Extraction:
    record: RateConfirmation
    model: str
    input_tokens: int
    output_tokens: int


class GeminiExtractor:
    def __init__(self, model: str | None = None, location: str | None = None):
        from google import genai

        self.model = model or os.environ.get("DOCPIPE_MODEL", "gemini-3.5-flash")
        self.client = genai.Client(vertexai=True, project=os.environ.get("GOOGLE_CLOUD_PROJECT"),
                                   location=location or os.environ.get("GOOGLE_CLOUD_LOCATION", "global"))

    def extract(self, pdf: bytes) -> Extraction:
        from google.genai import errors, types

        try:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=[types.Part.from_bytes(data=pdf, mime_type="application/pdf"), PROMPT],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RateConfirmation,
                    temperature=0,
                ),
            )
        except errors.ClientError as exc:  # 4xx: bad document, too large, etc.
            if exc.code == 429:
                raise  # quota: transient, let Pub/Sub redeliver
            raise PermanentError(f"Gemini rejected the document: {exc.code} {exc.message}") from exc
        try:
            record = RateConfirmation.model_validate_json(resp.text or "")
        except ValidationError as exc:
            raise PermanentError(f"model output did not match the schema: {exc.errors()[:3]}") from exc
        usage = resp.usage_metadata
        return Extraction(record, self.model, usage.prompt_token_count or 0, usage.candidates_token_count or 0)
