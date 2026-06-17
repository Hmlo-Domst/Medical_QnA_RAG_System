import json
import logging

logger = logging.getLogger("MedicalRAG.Utils")


def hard_truncate(raw_query: str, max_chars: int) -> str:
    """
    Backend defense: hard character-level block to prevent API token draining.
    Returns cleanly truncated string without any suffix to avoid polluting the router prompt.
    """
    if not raw_query:
        return ""
    if len(raw_query) > max_chars:
        logger.warning(f"Query hard-truncated from {len(raw_query)} to {max_chars} characters.")
        return raw_query[:max_chars].strip()
    return raw_query


def parse_json_safe(raw_string: str, fallback_dict: dict) -> dict:
    """
    Safely parses a JSON string into a dictionary.

    Handles two failure modes defensively:
    1. Markdown fence wrappers (```json ... ```) — some LLM endpoints wrap JSON
       in fences even when JSON mode is enforced. Stripped before parsing.
    2. Malformed or truncated JSON from network drops or partial model outputs.
       Falls back to `fallback_dict` on any parse failure without raising.
    """
    if not raw_string:
        logger.warning("[parse_json_safe] Received empty string. Returning fallback.")
        return fallback_dict

    raw_string = raw_string.strip()

    # Strip markdown code fences if present
    for fence in ("```json", "```"):
        if raw_string.startswith(fence):
            raw_string = raw_string[len(fence):]
            break
    raw_string = raw_string.rstrip("`").strip()

    try:
        return json.loads(raw_string)
    except json.JSONDecodeError as exc:
        logger.warning(
            f"[parse_json_safe] JSONDecodeError: {exc}. "
            f"Raw snippet (first 150 chars): {raw_string[:150]!r}"
        )
        return fallback_dict


def validate_source_urls(claims: list, valid_urls: set) -> list:
    """
    Validates each claim's source_url against the set of URLs actually retrieved
    from the vector database in this request cycle.

    Verification logic:
    - URL exists in valid_urls  -> kept as-is (verified source)
    - URL NOT in valid_urls     -> replaced with "unverified_citation" (hallucination blocked)
    - Claim has no source_url   -> skipped entirely
    - Claim is not a dict       -> skipped (malformed LLM output guard)

    Uses an explicit loop for readability and safe per-item error handling.
    """
    validated = []

    for claim in claims:
        # Guard: skip non-dict entries (malformed LLM output)
        if not isinstance(claim, dict):
            logger.warning(f"[validate_source_urls] Skipping non-dict claim: {claim!r}")
            continue

        url = claim.get("source_url", "")

        # Skip claims with no source URL
        if not url:
            continue

        # Mark as unverified if URL was not in this retrieval cycle's result set
        resolved_url = url if url in valid_urls else "unverified_citation"

        validated.append({**claim, "source_url": resolved_url})

    return validated