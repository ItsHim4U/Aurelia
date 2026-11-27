"""Founding Core LangGraph node modules and shared node parsing helpers."""

import json
import re
from collections.abc import Mapping
from typing import Any
from uuid import UUID

_CODE_FENCE_RE = re.compile(r"```(?:\s*[a-zA-Z0-9_-]+)?[ \t]*\r?\n?(.*?)```", re.DOTALL)
_OUTER_FENCE_TAG_RE = re.compile(r"^\s*[a-zA-Z0-9_-]*[ \t]*(?:\r?\n|$)")
_OPEN_FENCE_RE = re.compile(r"```(?:\s*[a-zA-Z0-9_-]+)?[ \t]*(?:\r?\n|$)")


def coerce_run_id(raw_run_id: str) -> UUID | str:
    """Parse UUID strings into UUID objects while preserving non-UUID run identifiers."""
    try:
        return UUID(str(raw_run_id))
    except ValueError:
        return str(raw_run_id)


def response_text(response: Any) -> str:
    """Extract normalized plain text from a LangChain message or mapping response."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    if isinstance(content, Mapping):
        return json.dumps(dict(content))
    return str(content).strip()


def _decode_json_objects(text: str) -> list[dict[str, Any]]:
    """Decode one or more JSON objects from raw or prose-wrapped text."""
    stripped = text.strip()
    if not stripped:
        return []
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, Mapping):
            return [dict(parsed)]
    except json.JSONDecodeError:
        pass

    results: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(stripped):
        idx = stripped.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(stripped, idx)
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        if isinstance(obj, Mapping):
            results.append(dict(obj))
        pos = max(end, idx + 1)
    return results


def strip_markdown_fences(text: str) -> str:
    """Strip outer or embedded markdown code fences while preserving inner JSON text."""
    stripped = text.strip()
    if not stripped:
        return ""
    if stripped.startswith("```") and stripped.endswith("```") and len(stripped) > 6:
        return _OUTER_FENCE_TAG_RE.sub("", stripped[3:-3], count=1).strip()
    match = _CODE_FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    if "```" in stripped:
        unclosed = _OPEN_FENCE_RE.sub("", stripped, count=1).strip()
        if unclosed.endswith("```"):
            unclosed = unclosed[:-3].strip()
        return unclosed
    return stripped


def extract_json_candidates(content: Any) -> list[dict[str, Any]]:
    """Extract candidate JSON objects from raw responses, fenced blocks, or surrounding prose."""
    if isinstance(content, Mapping):
        return [dict(content)]
    raw_content = getattr(content, "content", content)
    if isinstance(raw_content, Mapping):
        return [dict(raw_content)]

    text = response_text(content)
    if not text:
        return []

    candidate_blocks: list[str] = []
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```") and len(stripped) > 6:
        inner = _OUTER_FENCE_TAG_RE.sub("", stripped[3:-3], count=1).strip()
        if inner:
            candidate_blocks.append(inner)

    for match in _CODE_FENCE_RE.finditer(text):
        block = match.group(1).strip()
        if block and block not in candidate_blocks:
            candidate_blocks.append(block)

    if "```" in text:
        unclosed = _OPEN_FENCE_RE.sub("", text, count=1).strip()
        if unclosed.endswith("```"):
            unclosed = unclosed[:-3].strip()
        if unclosed and unclosed not in candidate_blocks:
            candidate_blocks.append(unclosed)

    if stripped not in candidate_blocks:
        candidate_blocks.append(stripped)

    extracted: list[dict[str, Any]] = []
    for block in candidate_blocks:
        for obj in _decode_json_objects(block):
            if obj not in extracted:
                extracted.append(obj)
    return extracted


def extract_json_dict(content: Any) -> dict[str, Any] | None:
    """Parse a JSON object from a model response or fenced code block."""
    candidates = extract_json_candidates(content)
    return candidates[0] if candidates else None


__all__ = [
    "coerce_run_id",
    "extract_json_candidates",
    "extract_json_dict",
    "response_text",
    "strip_markdown_fences",
]
