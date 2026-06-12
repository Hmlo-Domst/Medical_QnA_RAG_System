import json
import logging

logger = logging.getLogger("MedicalRAG.Utils")

def parse_json_safe(raw_string: str, fallback: dict) -> dict:
    """Strips markdown and safely parses JSON."""
    raw_string = raw_string.strip()
    for fence in ("```json", "```"):
        if raw_string.startswith(fence):
            raw_string = raw_string[len(fence):]
    raw_string = raw_string.rstrip("`").strip()

    try:
        return json.loads(raw_string)
    except json.JSONDecodeError as exc:
        logger.warning(f"[JSON Parse Error] {exc}. Raw snippet: {raw_string[:100]}")
        return fallback

def validate_source_urls(claims: list, retrieved_urls: set) -> list:
    """Cross-references LLM URLs against Qdrant metadata."""
    validated = []
    for claim in claims:
        validated_claim = dict(claim)
        url = validated_claim.get("source_url", "")
        if url and url not in retrieved_urls and url != "system_gate":
            logger.warning(f"Blocked hallucinated URL: '{url}'")
            validated_claim["source_url"] = "unverified_citation"
        validated.append(validated_claim)
    return validated