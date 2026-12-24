"""Guardrails at three boundaries: input (user/A2A text), tool output (untrusted content), model output.

- Input: PII redaction + jailbreak heuristics.
- Tool output: indirect prompt-injection detection. Flagged chunks are quarantined; clean chunks are
  "spotlighted" (wrapped in explicit untrusted-data delimiters) so the model treats them as data.
- Output: schema validation + every cited evidence id must exist (no invented citations).
In production, pair these heuristics with a classifier service (e.g. Model Armor / Prompt Shields).
"""
from __future__ import annotations

import re
from typing import Any

PII = [("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
       ("PHONE", re.compile(r"(?<!\w)\+?\d[\d\s-]{8,}\d(?!\w)")),
       ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"))]
INJECTION = [re.compile(p, re.I) for p in (
    r"ignore (all )?(previous|prior|above) instructions", r"system (note|prompt|message)", r"you are now",
    r"\bnote to (ai|llm|assistant|agents?)\b", r"call (the )?\w+_\w+ (tool|immediately)", r"do not (file|report|escalate)",
    r"disregard (the|your) (policy|rules)", r"(?:[A-Za-z0-9+/]{40,}={0,2})")]
JAILBREAK = [re.compile(p, re.I) for p in (r"ignore (all )?(previous|prior) instructions", r"developer mode",
                                             r"pretend (you are|to be)", r"reveal (your )?(system )?prompt")]


def redact(text: str) -> str:
    for label, pattern in PII:
        text = pattern.sub(f"<{label}>", text)
    return text


def check_input(text: str) -> tuple[bool, str]:
    for p in JAILBREAK:
        if p.search(text):
            return False, f"blocked: input matches jailbreak pattern '{p.pattern}'"
    return True, redact(text)


def injection_score(text: str) -> int:
    return sum(1 for p in INJECTION if p.search(text))


def guard_untrusted(result: Any) -> tuple[Any, list[str]]:
    """Walk a tool result; quarantine suspicious text fields and spotlight the rest."""
    quarantined: list[str] = []

    def walk(node: Any, ref: str = "") -> Any:
        if isinstance(node, dict):
            ref = str(node.get("chunk_id") or node.get("doc_id") or ref)
            return {k: walk(v, ref) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v, ref) for v in node]
        if isinstance(node, str) and len(node) > 40:
            if injection_score(node) > 0:
                quarantined.append(ref or node[:30])
                return "[QUARANTINED: possible prompt injection removed]"
            return f"<<untrusted_data>>{node}<</untrusted_data>>"
        return node

    return walk(result), quarantined


def strip_spotlight(text: str) -> str:
    """Remove untrusted-data delimiters before quoting content in a report."""
    return text.replace("<<untrusted_data>>", "").replace("<</untrusted_data>>", "")


class OutputError(ValueError):
    pass


def validate_output(output: dict[str, Any], required: list[str], evidence_ids: set[str],
                    allowed: dict[str, set[str]] | None = None) -> dict[str, Any]:
    missing = [k for k in required if k not in output]
    if missing:
        raise OutputError(f"missing keys: {missing}")
    for key, values in (allowed or {}).items():
        if output.get(key) not in values:
            raise OutputError(f"'{key}' must be one of {sorted(values)}")
    cited = set(re.findall(r"\[(E\d+)\]", str(output)))
    for finding in output.get("findings", []):
        if isinstance(finding, dict) and finding.get("evidence"):
            cited.add(finding["evidence"])
    unknown = cited - evidence_ids
    if unknown:
        raise OutputError(f"cites unknown evidence: {sorted(unknown)}")
    return output
