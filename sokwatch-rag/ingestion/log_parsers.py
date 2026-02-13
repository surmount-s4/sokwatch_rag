"""
SokWatch RAG — Log Format Parser Registry

Auto-detects and parses various security log formats encountered
in the SokWatch ecosystem (Sophos, FortiGate, Palo Alto, Syslog, JSON).

Each parser provides:
    - can_parse(line): check if this parser handles the format
    - extract_timestamp(line): parse the timestamp into a datetime
    - extract_metadata(line): extract structured fields (IPs, methods, etc.)
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


# ──────────────────────────────────────────────────────────────
# Base Parser
# ──────────────────────────────────────────────────────────────

class LogParser(ABC):
    """Base class for all log format parsers."""

    name: str = "base"

    @abstractmethod
    def can_parse(self, line: str) -> bool:
        """Return True if this parser can handle this log line."""
        ...

    @abstractmethod
    def extract_timestamp(self, line: str) -> datetime | None:
        """Extract and parse the timestamp from a log line."""
        ...

    @abstractmethod
    def extract_metadata(self, line: str) -> dict[str, Any]:
        """Extract structured metadata fields from a log line."""
        ...


# ──────────────────────────────────────────────────────────────
# Sophos Access Log Parser
# ──────────────────────────────────────────────────────────────

class SophosAccessLogParser(LogParser):
    """
    Parse Sophos/Apache-style access logs.

    Example:
        [27/Oct/2025:16:49:52 +0000] 172.16.0.51 "POST /webconsole/Controller? HTTP/1.1" 200 3167
    """

    name = "sophos_access"

    PATTERN = re.compile(
        r'\[(\d{2}/\w{3}/\d{4}:\d{2}:\d{2}:\d{2}\s[+\-]\d{4})\]\s+'
        r'(\d+\.\d+\.\d+\.\d+)\s+'
        r'"(\w+)\s+(\S+)\s+\S+"\s+'
        r'(\d+)\s+(\d+)'
    )

    def can_parse(self, line: str) -> bool:
        return bool(self.PATTERN.search(line))

    def extract_timestamp(self, line: str) -> datetime | None:
        match = self.PATTERN.search(line)
        if not match:
            return None
        try:
            return datetime.strptime(match.group(1), "%d/%b/%Y:%H:%M:%S %z")
        except ValueError:
            return None

    def extract_metadata(self, line: str) -> dict[str, Any]:
        match = self.PATTERN.search(line)
        if not match:
            return {"log_type": self.name}
        return {
            "log_type": self.name,
            "source_ip": match.group(2),
            "method": match.group(3),
            "endpoint": match.group(4),
            "status_code": int(match.group(5)),
            "response_size": int(match.group(6)),
        }


# ──────────────────────────────────────────────────────────────
# FortiGate Log Parser
# ──────────────────────────────────────────────────────────────

class FortiGateLogParser(LogParser):
    """
    Parse FortiGate key-value pair logs.

    Example:
        date=2025-10-27 time=16:49:52 devname="FGT" type="traffic" ...
    """

    name = "fortigate"

    DATE_TIME_PATTERN = re.compile(r'date=(\S+)\s+time=(\S+)')
    KV_PATTERN = re.compile(r'(\w+)="?([^"\s]+)"?')

    def can_parse(self, line: str) -> bool:
        return bool(self.DATE_TIME_PATTERN.search(line)) and (
            "devname=" in line or "device_id=FG" in line or "type=" in line
        )

    def extract_timestamp(self, line: str) -> datetime | None:
        match = self.DATE_TIME_PATTERN.search(line)
        if not match:
            return None
        try:
            return datetime.strptime(
                f"{match.group(1)} {match.group(2)}", "%Y-%m-%d %H:%M:%S"
            ).replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    def extract_metadata(self, line: str) -> dict[str, Any]:
        kv = dict(self.KV_PATTERN.findall(line))
        return {
            "log_type": self.name,
            "source_ip": kv.get("srcip", ""),
            "dest_ip": kv.get("dstip", ""),
            "source_port": kv.get("srcport", ""),
            "dest_port": kv.get("dstport", ""),
            "action": kv.get("action", ""),
            "protocol": kv.get("proto", kv.get("service", "")),
            "policy_id": kv.get("policyid", ""),
            "device_name": kv.get("devname", ""),
        }


# ──────────────────────────────────────────────────────────────
# Palo Alto Log Parser
# ──────────────────────────────────────────────────────────────

class PaloAltoLogParser(LogParser):
    """
    Parse Palo Alto comma-delimited CSV logs.

    Example:
        1,2025/10/27 16:49:52,0123456789,TRAFFIC,end,2305,...
    """

    name = "paloalto"

    # Starts with a number, then a YYYY/MM/DD timestamp
    PATTERN = re.compile(
        r'^\d+,(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}),\S+,(\w+),'
    )

    def can_parse(self, line: str) -> bool:
        return bool(self.PATTERN.match(line))

    def extract_timestamp(self, line: str) -> datetime | None:
        match = self.PATTERN.match(line)
        if not match:
            return None
        try:
            return datetime.strptime(
                match.group(1), "%Y/%m/%d %H:%M:%S"
            ).replace(tzinfo=timezone.utc)
        except ValueError:
            return None

    def extract_metadata(self, line: str) -> dict[str, Any]:
        fields = line.split(",")
        meta: dict[str, Any] = {"log_type": self.name}
        if len(fields) > 3:
            meta["event_type"] = fields[3]  # TRAFFIC, THREAT, etc.
        if len(fields) > 4:
            meta["action"] = fields[4]
        if len(fields) > 7:
            meta["source_ip"] = fields[7]
        if len(fields) > 8:
            meta["dest_ip"] = fields[8]
        return meta


# ──────────────────────────────────────────────────────────────
# Sophos Firewall (KV) Log Parser
# ──────────────────────────────────────────────────────────────

class SophosFirewallKVParser(LogParser):
    """
    Parse Sophos Firewall syslog key-value pair logs.

    Example:
        device="SFW" date=2025-10-27 time=16:49:52 log_type="Firewall" ...
    """

    name = "sophos_firewall"

    KV_PATTERN = re.compile(r'(\w+)="?([^"\s]+)"?')

    def can_parse(self, line: str) -> bool:
        return 'device="SFW"' in line or (
            "log_type=" in line and "log_subtype=" in line
        )

    def extract_timestamp(self, line: str) -> datetime | None:
        kv = dict(self.KV_PATTERN.findall(line))
        date_str = kv.get("date", "")
        time_str = kv.get("time", "")
        if date_str and time_str:
            try:
                return datetime.strptime(
                    f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S"
                ).replace(tzinfo=timezone.utc)
            except ValueError:
                pass
        return None

    def extract_metadata(self, line: str) -> dict[str, Any]:
        kv = dict(self.KV_PATTERN.findall(line))
        return {
            "log_type": self.name,
            "source_ip": kv.get("src_ip", kv.get("srcip", "")),
            "dest_ip": kv.get("dst_ip", kv.get("dstip", "")),
            "action": kv.get("fw_rule_action", kv.get("action", "")),
            "protocol": kv.get("protocol", ""),
            "log_subtype": kv.get("log_subtype", ""),
        }


# ──────────────────────────────────────────────────────────────
# JSON Log Parser
# ──────────────────────────────────────────────────────────────

class JSONLogParser(LogParser):
    """
    Parse JSON-structured log lines.

    Example:
        {"timestamp":"2025-10-27T16:49:52Z","action":"drop","src":"1.2.3.4"}
    """

    name = "json_log"

    TIMESTAMP_KEYS = ("timestamp", "@timestamp", "time", "datetime", "date", "ts")

    def can_parse(self, line: str) -> bool:
        stripped = line.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            return False
        try:
            data = json.loads(stripped)
            return any(k in data for k in self.TIMESTAMP_KEYS)
        except (json.JSONDecodeError, TypeError):
            return False

    def extract_timestamp(self, line: str) -> datetime | None:
        try:
            data = json.loads(line.strip())
        except (json.JSONDecodeError, TypeError):
            return None

        for key in self.TIMESTAMP_KEYS:
            if key in data:
                ts_val = data[key]
                if isinstance(ts_val, (int, float)):
                    return datetime.fromtimestamp(ts_val, tz=timezone.utc)
                for fmt in (
                    "%Y-%m-%dT%H:%M:%SZ",
                    "%Y-%m-%dT%H:%M:%S%z",
                    "%Y-%m-%dT%H:%M:%S.%fZ",
                    "%Y-%m-%d %H:%M:%S",
                ):
                    try:
                        return datetime.strptime(str(ts_val), fmt).replace(
                            tzinfo=timezone.utc
                        )
                    except ValueError:
                        continue
        return None

    def extract_metadata(self, line: str) -> dict[str, Any]:
        meta: dict[str, Any] = {"log_type": self.name}
        try:
            data = json.loads(line.strip())
            for key in ("src", "src_ip", "source_ip", "srcip"):
                if key in data:
                    meta["source_ip"] = str(data[key])
                    break
            for key in ("dst", "dst_ip", "dest_ip", "dstip"):
                if key in data:
                    meta["dest_ip"] = str(data[key])
                    break
            if "action" in data:
                meta["action"] = str(data["action"])
            if "severity" in data:
                meta["severity"] = str(data["severity"])
        except (json.JSONDecodeError, TypeError):
            pass
        return meta


# ──────────────────────────────────────────────────────────────
# Generic Syslog Parser (broadest fallback)
# ──────────────────────────────────────────────────────────────

class SyslogParser(LogParser):
    """
    Parse generic BSD-style syslog.

    Example:
        Oct 27 16:49:52 server01 sshd[1234]: Failed password for root ...
    """

    name = "syslog"

    PATTERN = re.compile(
        r'^(\w{3}\s+\d+\s+\d{2}:\d{2}:\d{2})\s+(\S+)\s+(\S+?)(?:\[(\d+)\])?:\s*(.*)'
    )

    def can_parse(self, line: str) -> bool:
        return bool(self.PATTERN.match(line))

    def extract_timestamp(self, line: str) -> datetime | None:
        match = self.PATTERN.match(line)
        if not match:
            return None
        try:
            ts = datetime.strptime(match.group(1), "%b %d %H:%M:%S")
            # Syslog timestamps lack year — assume current year
            ts = ts.replace(year=datetime.now().year, tzinfo=timezone.utc)
            return ts
        except ValueError:
            return None

    def extract_metadata(self, line: str) -> dict[str, Any]:
        match = self.PATTERN.match(line)
        if not match:
            return {"log_type": self.name}
        return {
            "log_type": self.name,
            "hostname": match.group(2),
            "process": match.group(3),
            "pid": match.group(4) or "",
            "message": match.group(5)[:200],  # truncate for metadata
        }


# ──────────────────────────────────────────────────────────────
# Registry — ordered from most specific to most generic
# ──────────────────────────────────────────────────────────────

LOG_PARSERS: list[LogParser] = [
    SophosAccessLogParser(),
    FortiGateLogParser(),
    PaloAltoLogParser(),
    SophosFirewallKVParser(),
    JSONLogParser(),
    SyslogParser(),  # broadest fallback — must be last
]


def detect_log_parser(lines: list[str]) -> LogParser | None:
    """
    Auto-detect the log format by scoring sample lines against all parsers.

    Args:
        lines: Sample lines from the document (typically first 10-20)

    Returns:
        The best-matching LogParser, or None if no parser matches.
    """
    sample = [l for l in lines[:20] if l.strip()]
    if not sample:
        return None

    scores: dict[str, tuple[int, LogParser]] = {}

    for parser in LOG_PARSERS:
        score = sum(1 for line in sample if parser.can_parse(line))
        if score > 0:
            scores[parser.name] = (score, parser)

    if not scores:
        return None

    best_name = max(scores, key=lambda k: scores[k][0])
    best_score, best_parser = scores[best_name]

    # Require at least 30% of sample lines to match
    if best_score / len(sample) < 0.3:
        logger.debug(
            "low_parser_confidence",
            parser=best_name,
            score=best_score,
            sample_size=len(sample),
        )
        return None

    logger.info(
        "log_parser_detected",
        parser=best_name,
        score=best_score,
        sample_size=len(sample),
    )
    return best_parser
