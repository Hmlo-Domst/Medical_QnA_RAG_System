import json
import logging

logger = logging.getLogger("MedicalRAG.Utils")

INVALID_SOURCE_SENTINELS = {"", "unknown_source", "unverified_citation"}


def hard_truncate(raw_query: str, max_chars: int) -> str:
    """Hard character-level cap without suffix pollution."""
    if not raw_query or max_chars <= 0:
        return ""
    if len(raw_query) > max_chars:
        logger.warning(f"Query hard-truncated from {len(raw_query)} to {max_chars} characters.")
        return raw_query[:max_chars].strip()
    return raw_query.strip()


def parse_json_safe(raw_string: str, fallback_dict: dict) -> dict:
    """Safely parses a JSON object from LLM output, handling fences and extra text."""
    if not raw_string or not isinstance(raw_string, str):
        logger.warning("[parse_json_safe] Empty or non-string input. Returning fallback.")
        return fallback_dict.copy()

    cleaned = raw_string.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else fallback_dict.copy()
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else fallback_dict.copy()
            except json.JSONDecodeError as exc:
                logger.warning(f"[parse_json_safe] Fallback JSONDecodeError: {exc}")
        logger.warning(f"[parse_json_safe] Unparseable output snippet: {cleaned[:150]!r}")
        return fallback_dict.copy()


def validate_source_urls(claims: list, valid_urls: set) -> list:
    """Verifies claim source_url values against retrieved URLs; flags mismatches."""
    if not isinstance(claims, list):
        return []

    allowed_urls = {u for u in valid_urls if isinstance(u, str) and u.strip() and u.strip() not in INVALID_SOURCE_SENTINELS}
    validated = []

    for claim in claims:
        if not isinstance(claim, dict):
            logger.warning(f"[validate_source_urls] Skipping non-dict claim: {claim!r}")
            continue

        url = str(claim.get("source_url", "")).strip()
        if not url:
            continue

        resolved_url = url if url in allowed_urls else "unverified_citation"
        validated.append({**claim, "source_url": resolved_url})

    return validated