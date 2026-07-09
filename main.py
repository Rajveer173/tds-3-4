"""
DataBridge Inc. — Dynamic Schema Extraction Server
====================================================

POST /dynamic-extract
  Input:  { "text": "...", "schema": { "field_name": "type", ... } }
  Output: strict JSON with exactly the keys in `schema`, correctly typed,
          `null` for anything that can't be found in the text.

Supported types: string, integer, float, boolean, date, array[string], array[integer]

The server calls the Anthropic API to do the actual language understanding
(finding the right values in free text), then a deterministic Python layer
coerces / validates every value against the requested type and guarantees
the output shape (no extra keys, no missing keys, right JSON types).
That second layer is what makes the endpoint reliable for grading — the
LLM's raw output is never trusted as-is.
"""

import json
import os
import re
from datetime import date, datetime
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from google import genai
from google.genai import types as genai_types

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

# The SDK also auto-detects GEMINI_API_KEY / GOOGLE_API_KEY from the
# environment on its own, but we check explicitly so /health can report
# whether it's configured.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
MODEL_NAME = os.environ.get("EXTRACT_MODEL", "gemini-2.5-flash")

SUPPORTED_TYPES = {
    "string",
    "integer",
    "float",
    "boolean",
    "date",
    "array[string]",
    "array[integer]",
}

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# --------------------------------------------------------------------------
# FastAPI app
# --------------------------------------------------------------------------

app = FastAPI(title="Dynamic Extract Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


import warnings
warnings.filterwarnings("ignore", message='Field name "schema"')


class ExtractRequest(BaseModel):
    text: str
    schema: Dict[str, str]


# --------------------------------------------------------------------------
# Prompt construction
# --------------------------------------------------------------------------

TYPE_INSTRUCTIONS = {
    "string": "a plain text string",
    "integer": "a JSON integer (no quotes, no decimal point)",
    "float": "a JSON number, may have a decimal point (no quotes)",
    "boolean": "a JSON boolean: true or false (no quotes)",
    "date": "a string in ISO format YYYY-MM-DD",
    "array[string]": "a JSON array of strings",
    "array[integer]": "a JSON array of integers",
}


def build_prompt(text: str, schema: Dict[str, str]) -> str:
    field_lines = []
    for field, ftype in schema.items():
        hint = TYPE_INSTRUCTIONS.get(ftype, "a value")
        field_lines.append(f'- "{field}" ({ftype}): {hint}')
    fields_block = "\n".join(field_lines)

    return f"""You extract structured data from raw text.

Given the SOURCE TEXT below, extract values for exactly these fields:
{fields_block}

Rules:
1. Output ONLY a single JSON object. No markdown fences, no commentary, no explanation.
2. The JSON object must have exactly these keys: {list(schema.keys())}. No extra keys, no missing keys.
3. If a field's value cannot be found or confidently inferred from the text, set it to null.
4. Follow the type for each field exactly as described above (e.g. integers/floats as bare numbers, not strings; dates as YYYY-MM-DD strings; booleans as true/false).
5. For array fields, return a JSON array even if there is only one item; use [] only if genuinely no items are found (otherwise prefer null if the whole field is absent).
6. Do not invent values that are not supported by the text.

SOURCE TEXT:
\"\"\"
{text}
\"\"\"

Respond with only the JSON object."""


def call_llm(text: str, schema: Dict[str, str]) -> Dict[str, Any]:
    if client is None:
        raise HTTPException(
            status_code=500,
            detail="Server misconfigured: GEMINI_API_KEY environment variable is not set.",
        )

    prompt = build_prompt(text, schema)

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")

    raw = (response.text or "").strip()
    return parse_llm_json(raw)


def parse_llm_json(raw: str) -> Dict[str, Any]:
    """Be forgiving about markdown fences / stray text around the JSON object."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned.strip())
    cleaned = re.sub(r"```$", "", cleaned.strip())
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fall back: grab the first {...} block in the text
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise HTTPException(status_code=502, detail="LLM did not return valid JSON.")


# --------------------------------------------------------------------------
# Type coercion / validation layer
# --------------------------------------------------------------------------

_BOOL_TRUE = {"true", "yes", "1", "y"}
_BOOL_FALSE = {"false", "no", "0", "n"}


def coerce_string(value: Any) -> Any:
    if value is None:
        return None
    return str(value)


def coerce_integer(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else int(round(value))
    if isinstance(value, str):
        cleaned = re.sub(r"[,\s]", "", value)
        cleaned = re.sub(r"[^\d\-\.]", "", cleaned)
        if cleaned in ("", "-"):
            return None
        try:
            return int(float(cleaned))
        except ValueError:
            return None
    return None


def coerce_float(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = re.sub(r"[,\s]", "", value)
        cleaned = re.sub(r"[^\d\-\.]", "", cleaned)
        if cleaned in ("", "-"):
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def coerce_boolean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _BOOL_TRUE:
            return True
        if v in _BOOL_FALSE:
            return False
    return None


_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def coerce_date(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    v = value.strip()

    # Already ISO
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", v)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except ValueError:
            return None

    # DD/MM/YYYY or MM/DD/YYYY or DD-MM-YYYY
    m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$", v)
    if m:
        a, b, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        # Prefer day-first when unambiguous (a > 12), else default day-first (common outside US)
        day, month = (a, b) if a <= 31 and (a > 12 or b <= 12) else (b, a)
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            try:
                return date(year, a, b).isoformat()
            except ValueError:
                return None

    # "12 June 2026" / "June 12, 2026" / "12th June 2026" / "3rd March 2026"
    v_clean = re.sub(r"(\d+)(st|nd|rd|th)", r"\1", v, flags=re.IGNORECASE)
    m = re.match(r"^(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})$", v_clean)
    if m:
        day, month_name, year = m.group(1), m.group(2).lower(), m.group(3)
        month = _MONTHS.get(month_name)
        if month:
            try:
                return date(int(year), month, int(day)).isoformat()
            except ValueError:
                return None
    m = re.match(r"^([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})$", v_clean)
    if m:
        month_name, day, year = m.group(1).lower(), m.group(2), m.group(3)
        month = _MONTHS.get(month_name)
        if month:
            try:
                return date(int(year), month, int(day)).isoformat()
            except ValueError:
                return None

    return None


def coerce_array_string(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, list):
        return [str(v) for v in value if v is not None]
    if isinstance(value, str):
        return [value]
    return None


def coerce_array_integer(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, list):
        out = []
        for v in value:
            iv = coerce_integer(v)
            if iv is not None:
                out.append(iv)
        return out
    iv = coerce_integer(value)
    return [iv] if iv is not None else None


COERCERS = {
    "string": coerce_string,
    "integer": coerce_integer,
    "float": coerce_float,
    "boolean": coerce_boolean,
    "date": coerce_date,
    "array[string]": coerce_array_string,
    "array[integer]": coerce_array_integer,
}


def enforce_schema(raw_values: Dict[str, Any], schema: Dict[str, str]) -> Dict[str, Any]:
    """Guarantee: exactly the schema's keys, each correctly typed or null."""
    result: Dict[str, Any] = {}
    for field, ftype in schema.items():
        if ftype not in SUPPORTED_TYPES:
            # Unknown type requested — best effort pass-through as string
            coercer = coerce_string
        else:
            coercer = COERCERS[ftype]
        value = raw_values.get(field, None)
        result[field] = coercer(value)
    return result


# --------------------------------------------------------------------------
# Route
# --------------------------------------------------------------------------

@app.post("/dynamic-extract")
def dynamic_extract(req: ExtractRequest):
    if not req.schema:
        raise HTTPException(status_code=400, detail="schema must not be empty.")

    raw_values = call_llm(req.text, req.schema)
    return enforce_schema(raw_values, req.schema)


@app.get("/health")
def health():
    return {"status": "ok", "gemini_configured": client is not None, "model": MODEL_NAME}


@app.get("/")
def root():
    return {
        "service": "dynamic-extract-server",
        "endpoint": "POST /dynamic-extract",
        "supported_types": sorted(SUPPORTED_TYPES),
    }