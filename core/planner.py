from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
import requests


SYSTEM_INSTRUCTIONS = """
You are the query planner for a CSV data-analysis application.
Return exactly one JSON object and no Markdown fences or extra text.
You must only use columns present in the supplied schema.
Do not generate Python, SQL, shell commands, imports, file operations, or network requests.
Choose exactly one intent from:
preview, describe, aggregate, filter, sort, top_n, value_counts, correlation, missing_values, duplicates, chart, unknown.

JSON fields:
- intent: required string
- explanation: short plain-English explanation
- filters: optional array of {column, operator, value}; operators:
  equals, not_equals, contains, gt, gte, lt, lte, in, is_null, not_null
- aggregate: group_by (array), aggregations (array of {column, function, alias});
  functions: sum, mean, median, min, max, count, nunique, std
- filter: optional columns array
- sort/top_n: sort_by, ascending (boolean), limit (integer), optional columns
- value_counts: column, limit
- describe: optional columns array
- correlation: optional numeric columns array
- chart: chart_type (bar, line, scatter, histogram, box, pie), x, optional y, limit
For charts, use histogram for a single numeric distribution; scatter for relationships between
two numeric columns; line for time/order trends; bar for category comparisons; pie only for
a small number of categories. If the request is ambiguous or cannot be answered from the schema,
use intent "unknown" and explain what clarification is needed.
Do not invent column names. Do not claim results; the application will calculate them.
"""


class GeminiAPIError(RuntimeError):
    pass


def _extract_json(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise GeminiAPIError("Gemini did not return a valid JSON analysis plan.") from exc
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as inner:
            raise GeminiAPIError("Gemini returned malformed JSON. Please try again.") from inner
    if not isinstance(value, dict):
        raise GeminiAPIError("Gemini returned a JSON value that was not an object.")
    return value


def generate_plan(
    question: str,
    profile: dict,
    api_key: str,
    model: str = "gemini-4-hydrogen",
    timeout: int = 60,
    conversation_context: list[dict] | None = None,
) -> dict:
    if not api_key or not api_key.strip():
        raise GeminiAPIError("Add your Gemini API key in the sidebar to use AI mode.")
    if not re.fullmatch(r"[A-Za-z0-9._-]{2,100}", model):
        raise GeminiAPIError("The model name contains unsupported characters.")

    schema = [
        {
            "name": c["name"],
            "dtype": c["dtype"],
            "missing": c["missing"],
            "unique": c["unique"],
        }
        for c in profile["columns"]
    ]
    prompt = (
        SYSTEM_INSTRUCTIONS
        + "\nDATASET PROFILE (schema only; no data rows):\n"
        + json.dumps(
            {
                "row_count": profile["row_count"],
                "column_count": profile["column_count"],
                "columns": schema,
            },
            ensure_ascii=False,
        )
        + "\nRECENT CONVERSATION CONTEXT (questions and short summaries only):\n"
        + json.dumps(conversation_context or [], ensure_ascii=False)[:5000]
        + "\nUSER QUESTION:\n"
        + question[:2000]
        + "\nInterpret follow-up questions using this context, but use only the current dataset schema. "
        + "Return one JSON object now."
    )

    response_schema = {
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "enum": [
                    "preview", "describe", "aggregate", "filter", "sort",
                    "top_n", "value_counts", "correlation", "missing_values",
                    "duplicates", "chart", "unknown",
                ],
            },
            "explanation": {"type": "string"},
            "filters": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "column": {"type": "string"},
                        "operator": {
                            "type": "string",
                            "enum": [
                                "equals", "not_equals", "contains", "gt", "gte",
                                "lt", "lte", "in", "is_null", "not_null",
                            ],
                        },
                        "value": {},
                    },
                    "required": ["column", "operator"],
                },
            },
            "group_by": {"type": "array", "items": {"type": "string"}},
            "aggregations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "column": {"type": "string"},
                        "function": {
                            "type": "string",
                            "enum": [
                                "sum", "mean", "median", "min", "max",
                                "count", "nunique", "std",
                            ],
                        },
                        "alias": {"type": "string"},
                    },
                    "required": ["column", "function"],
                },
            },
            "columns": {"type": "array", "items": {"type": "string"}},
            "sort_by": {"type": "string"},
            "ascending": {"type": "boolean"},
            "limit": {"type": "integer"},
            "column": {"type": "string"},
            "chart_type": {
                "type": "string",
                "enum": ["bar", "line", "scatter", "histogram", "box", "pie"],
            },
            "x": {"type": "string"},
            "y": {"type": "string"},
        },
        "required": ["intent", "explanation"],
    }

    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    try:
        response = requests.post(
            url,
            headers={"x-goog-api-key": api_key.strip()},
            json={
                "model": model,
                "input": prompt,
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": response_schema,
                },
            },
            timeout=timeout,
        )
    except requests.RequestException as exc:
        raise GeminiAPIError(
            "Could not connect to Gemini. Check your internet connection and try again."
        ) from exc

    if response.status_code != 200:
        try:
            details = response.json().get("error", {}).get("message", "")
        except Exception:
            details = response.text[:300]
        raise GeminiAPIError(
            f"Gemini API returned HTTP {response.status_code}. {details}".strip()
        )

    try:
        payload = response.json()
        output_text = payload.get("output_text")
        if not isinstance(output_text, str) or not output_text.strip():
            output_text = None
            for step in reversed(payload.get("steps", [])):
                if step.get("type") == "model_output":
                    for part in step.get("content", []):
                        if part.get("type") == "text" and isinstance(part.get("text"), str):
                            output_text = part["text"]
                            break
                if output_text:
                    break
        if not output_text:
            raise KeyError("No model_output text found")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise GeminiAPIError(
            "Gemini returned an unexpected response. Check the selected model and API key."
        ) from exc
    return _extract_json(output_text)



def _mentioned_column(candidates, question: str):
    q = re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()
    for column in candidates:
        normalized = re.sub(r"[^a-z0-9]+", " ", str(column).lower()).strip()
        if normalized and re.search(rf"\b{re.escape(normalized)}\b", q):
            return column
    aliases = {
        "revenue": ["sales", "revenue", "amount"],
        "income": ["sales", "revenue", "income"],
        "earnings": ["profit", "earnings"],
        "quantity": ["quantity", "units"],
        "price": ["unit price", "price"],
    }
    for term, names in aliases.items():
        if term in q:
            for column in candidates:
                normalized = str(column).lower()
                if any(name in normalized for name in names):
                    return column
    return None


def offline_plan(question: str, df: pd.DataFrame) -> dict:
    """Small local demo planner for common requests when Gemini is not configured."""
    q = question.lower()
    numeric = list(df.select_dtypes(include="number").columns)
    categorical = [
        c for c in df.columns
        if c not in numeric and df[c].nunique(dropna=True) <= 100
    ]

    if any(word in q for word in ["preview", "show rows", "first rows", "head"]):
        return {"intent": "preview", "explanation": "Showing a preview of the dataset."}

    if any(word in q for word in ["describe", "summary statistics", "statistics", "profile"]):
        return {
            "intent": "describe",
            "columns": [str(c) for c in df.columns[:30]],
            "explanation": "Showing descriptive statistics for the dataset.",
        }

    if "missing" in q or "null" in q or "nan" in q:
        return {
            "intent": "missing_values",
            "explanation": "Checking missing values in every column.",
        }

    if "duplicate" in q or "repeated rows" in q:
        return {
            "intent": "duplicates",
            "explanation": "Checking for duplicate rows.",
        }

    if "correlation" in q or "correlate" in q:
        return {
            "intent": "correlation",
            "explanation": "Calculating correlations between numeric columns.",
        }

    if "distribution" in q or "histogram" in q:
        chosen = _mentioned_column(numeric, q) or (numeric[0] if numeric else None)
        if chosen is not None:
            return {
                "intent": "chart",
                "chart_type": "histogram",
                "x": str(chosen),
                "limit": 1000,
                "explanation": f"Showing the distribution of {chosen}.",
            }

    if any(word in q for word in ["average", "mean"]):
        if numeric:
            measure = _mentioned_column(numeric, q) or numeric[0]
            group = _mentioned_column(categorical, q)
            if group is None and " by " in q and categorical:
                group = categorical[0]
            return {
                "intent": "aggregate",
                "group_by": [str(group)] if group is not None else [],
                "aggregations": [
                    {
                        "column": str(measure),
                        "function": "mean",
                        "alias": f"average_{measure}",
                    }
                ],
                "explanation": f"Calculating the average of {measure}"
                + (f" by {group}." if group is not None else "."),
            }

    if any(word in q for word in ["top", "highest", "largest", "most"]):
        if numeric:
            measure = _mentioned_column(numeric, q) or numeric[0]
            return {
                "intent": "top_n",
                "sort_by": str(measure),
                "ascending": False,
                "limit": 10,
                "explanation": f"Showing the 10 highest rows by {measure}.",
            }

    if any(word in q for word in ["count", "frequency", "distribution"]):
        if categorical:
            category = _mentioned_column(categorical, q) or categorical[0]
            return {
                "intent": "value_counts",
                "column": str(category),
                "limit": 20,
                "explanation": f"Counting values in {category}.",
            }

    return {
        "intent": "unknown",
        "explanation": (
            "Offline demo mode supports preview, descriptive statistics, correlations, "
            "average, top 10, distribution charts, and value counts. Add a Gemini API key "
            "and enable AI mode for more flexible natural-language questions."
        ),
    }
