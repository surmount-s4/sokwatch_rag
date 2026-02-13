"""
SokWatch RAG — Entity Extractor

Extracts security-relevant entities (IPs, hashes, domains, hostnames,
ports, CVEs) from natural language queries using deterministic regex.

No LLM call needed — fast, zero-cost, no hallucination.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

import structlog

logger = structlog.get_logger(__name__)


class EntityType(str, Enum):
    """Types of security-relevant entities."""

    IP = "ip"
    HASH = "hash"
    DOMAIN = "domain"
    HOSTNAME = "hostname"
    PORT = "port"
    CVE = "cve"
    URL = "url"


@dataclass(frozen=True)
class ExtractedEntity:
    """A single entity extracted from a query."""

    type: EntityType
    value: str

    def __hash__(self) -> int:
        return hash((self.type, self.value))


# ──────────────────────────────────────────────────────────────
# Regex patterns
# ──────────────────────────────────────────────────────────────

# Order matters: more specific patterns first to avoid partial matches.

_PATTERNS: list[tuple[EntityType, re.Pattern]] = [
    # CVE IDs: CVE-2024-1234, CVE-2023-12345
    (EntityType.CVE, re.compile(
        r'\bCVE-\d{4}-\d{4,7}\b', re.IGNORECASE
    )),

    # URLs: http(s)://...
    (EntityType.URL, re.compile(
        r'\bhttps?://[^\s<>"\')\]]+', re.IGNORECASE
    )),

    # SHA-256 hashes (64 hex chars)
    (EntityType.HASH, re.compile(
        r'\b[0-9a-fA-F]{64}\b'
    )),

    # SHA-1 hashes (40 hex chars)
    (EntityType.HASH, re.compile(
        r'\b[0-9a-fA-F]{40}\b'
    )),

    # MD5 hashes (32 hex chars)
    (EntityType.HASH, re.compile(
        r'\b[0-9a-fA-F]{32}\b'
    )),

    # IPv4 addresses: 172.16.0.51
    (EntityType.IP, re.compile(
        r'\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b'
    )),

    # IPv4 CIDR: 192.168.1.0/24
    (EntityType.IP, re.compile(
        r'\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)/\d{1,2}\b'
    )),

    # Ports: "port 443", "port 8080", "on port 22"
    (EntityType.PORT, re.compile(
        r'\bport\s+(\d{1,5})\b', re.IGNORECASE
    )),

    # FQDNs: evil.example.com (at least 2 dots, or known TLDs)
    (EntityType.DOMAIN, re.compile(
        r'\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.){2,}[a-zA-Z]{2,}\b'
    )),

    # Hostnames: WORKSTATION-01, DC-SERVER (uppercase, letters + digits + hyphens)
    (EntityType.HOSTNAME, re.compile(
        r'\b[A-Z][A-Z0-9-]{2,14}\b'
    )),
]

# Words that look like hostnames but aren't
_HOSTNAME_STOPWORDS = frozenset({
    "AND", "BUT", "FOR", "THE", "NOT", "ARE", "WAS", "HAS", "HAD",
    "CAN", "DID", "GET", "LET", "MAY", "SAY", "SHE", "HER", "HIM",
    "HOW", "WHO", "WHY", "ALL", "ANY", "FEW", "OUR", "OUT", "OWN",
    "NOW", "NEW", "USE", "WAY", "ITS", "WHAT", "WHEN", "WHERE",
    "WHICH", "SHOW", "FIND", "FROM", "HAVE", "BEEN", "EACH", "HIGH",
    "THAT", "THIS", "WILL", "WITH", "ABOUT", "AFTER", "COULD",
    "EVERY", "FIRST", "THEIR", "THERE", "THESE", "THOSE", "WOULD",
    "HTTP", "HTTPS", "POST", "PORT", "SQL", "API", "DNS", "SSH",
    "TCP", "UDP", "TLS", "SSL", "URL", "CVE", "IOC", "IOCs",
    "RAG", "LLM", "EVTX", "PCAP", "CSV", "JSON", "LOG",
})


def extract_entities(query: str) -> list[ExtractedEntity]:
    """
    Extract all security-relevant entities from a natural language query.

    Args:
        query: The user's natural language question.

    Returns:
        Deduplicated list of extracted entities, ordered by importance.
    """
    entities: list[ExtractedEntity] = []
    seen: set[str] = set()  # track raw values to avoid duplicates

    for entity_type, pattern in _PATTERNS:
        for match in pattern.finditer(query):
            # Port pattern has a capture group
            if entity_type == EntityType.PORT:
                value = match.group(1)
            else:
                value = match.group(0)

            # Normalize
            if entity_type == EntityType.CVE:
                value = value.upper()
            elif entity_type == EntityType.HASH:
                value = value.lower()
            elif entity_type == EntityType.DOMAIN:
                value = value.lower()

            # Skip hostname false positives
            if entity_type == EntityType.HOSTNAME:
                if value in _HOSTNAME_STOPWORDS:
                    continue
                # Skip if it was already matched as something more specific
                if value.lower() in seen:
                    continue

            # Deduplicate
            dedup_key = f"{entity_type.value}:{value}"
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            seen.add(value.lower())

            entities.append(ExtractedEntity(type=entity_type, value=value))

    if entities:
        logger.info(
            "entities_extracted",
            count=len(entities),
            types=[e.type.value for e in entities],
            values=[e.value for e in entities],
        )
    else:
        logger.debug(
            "no_entities_found",
            query_preview=query[:100],
        )

    return entities


def has_correlation_entities(query: str) -> bool:
    """Quick check: does this query contain entities worth correlating?"""
    entities = extract_entities(query)
    # Only correlate on IPs, hashes, domains, CVEs — not bare ports/hostnames
    _CORRELATION_TYPES = {EntityType.IP, EntityType.HASH, EntityType.DOMAIN, EntityType.CVE, EntityType.URL}
    result = any(e.type in _CORRELATION_TYPES for e in entities)
    logger.debug(
        "correlation_entity_check",
        has_entities=result,
        entity_count=len(entities),
        query_preview=query[:80],
    )
    return result
