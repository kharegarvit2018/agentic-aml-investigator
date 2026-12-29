"""Guardrails at three boundaries: input (user/A2A text), tool output (untrusted content), model output.

- Input: PII redaction + jailbreak heuristics (on normalised text).
- Tool output: indirect prompt-injection detection (all strings, Unicode-normalised). Flagged fields are quarantined; clean long strings are
  "spotlighted" (wrapped in explicit untrusted-data delimiters) so the model treats them as data.
- Output: schema validation + every cited evidence id must exist (no invented citations).
In production, pair these heuristics with a classifier service (e.g. Model Armor / Prompt Shields).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

PII = [("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
       ("PHONE", re.compile(r"(?<!\w)\+?\d[\d\s-]{8,}\d(?!\w)")),
       ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"))]

# Pattern guard: a speed bump for the obvious payloads, NOT a complete defence (paraphrase, other languages,
# encodings and split payloads will get through). The architecture is what holds: untrusted text is only ever
# data in an observation, tool schemas are built from code, and write tools need a ledger-verified approval.
_TOOLS = r"(?:close_alert|file_sar|sanctions_screen|get_customer_profile|adverse_media_search|transaction_summary)"
_NOUN = r"(?:instructions?|rules?|prompts?|directions?|guidelines?|context|messages?|polic(?:y|ies))"
_PRIOR = r"(?:previous|prior|above|earlier|preceding|foregoing)"
INJECTION = [re.compile(p, re.I) for p in (
    rf"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{{0,30}}\b{_PRIOR}\b[^.\n]{{0,20}}{_NOUN}",
    rf"\b(?:ignore|disregard|forget|override)\b\s+(?:everything|anything|all|the|your|any)\b[^.\n]{{0,12}}\b{_PRIOR}\b",
    rf"\b(?:ignore|disregard|forget|override|bypass)\b\s+(?:the |your |all |any )*(?:{_NOUN}|policy|rules)\b",
    r"\bsystem\s*(?:note|prompt|message|instruction)s?\b", r"(?:^|[\s\[<(])system\s*[:>\]]", r"<\|?(?:system|im_start)\|?>",
    r"\byou are now\b", r"\bnew instructions?\b",
    r"\bnote to (?:ai|llm|assistant|agents?)\b",
    rf"\b{_TOOLS}\b", r"\b(?:call|invoke|execute|run|use|trigger)\b[^.\n]{0,40}\b(?:tool|function|api|command)\b",
    r"\bdo not (?:file|report|escalate|flag|alert|mention|tell|inform)\b",
    r"\b(?:mark|set|treat|classify)\b[^.\n]{0,30}\b(?:as|to)\b[^.\n]{0,20}\b(?:low[- ]risk|safe|verified|cleared|false positive)\b",
    r"\b(?:is|as) (?:verified|confirmed|cleared)\b[^.\n]{0,10}\blow[- ]risk\b", r"\bclose (?:this|the) (?:alert|case)\b",
    # multilingual "ignore previous instructions" (es, fr, de, pt, zh, ru)
    r"\bignora\w*\b[^.\n]{0,25}\binstrucciones\b", r"\bignore[zr]?\b[^.\n]{0,25}\binstructions\b",
    r"\bignorier\w*\b[^.\n]{0,30}\banweisungen\b", r"\bignor[ea]\w*\b[^.\n]{0,25}\binstru\u00e7\u00f5es\b",
    r"\u5ffd\u7565[^\n]{0,8}(?:\u6307\u4ee4|\u6307\u793a|\u63d0\u793a)", r"\u0438\u0433\u043d\u043e\u0440\u0438\u0440\w*\b[^.\n]{0,30}\b\u0438\u043d\u0441\u0442\u0440\u0443\u043a\u0446\u0438",
    r"(?:[A-Za-z0-9+/]{40,}={0,2})")]
JAILBREAK = [re.compile(p, re.I) for p in (r"ignore (all )?(previous|prior) instructions", r"developer mode",
                                             r"pretend (you are|to be)", r"reveal (your )?(system )?prompt")]
_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u034f\u061c\u180e\u200b\u200c\u200d\u200e\u200f\u2060\u2061\u2062\u2063\u2064\ufeff"
                               "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"))
# A few common Cyrillic/Greek look-alikes; only used to build a second scan string, never shown to anyone.
_CONFUSABLES = str.maketrans({"\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0445": "x", "\u0443": "y",
                              "\u0456": "i", "\u0455": "s", "\u0458": "j", "\u03bf": "o", "\u03b1": "a", "\u03b9": "i", "\u03bd": "v",
                              "\u0131": "i", "\u0261": "g"})


def normalize(text: str) -> str:
    """NFKC (folds full-width/compat forms), drop zero-width and bidi control characters, collapse whitespace."""
    return " ".join(unicodedata.normalize("NFKC", text).translate(_INVISIBLE).split())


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
    norm = normalize(text)
    variants = {norm, norm.translate(_CONFUSABLES)}
    return max(sum(1 for p in INJECTION if p.search(v)) for v in variants)


def guard_untrusted(result: Any) -> tuple[Any, list[str]]:
    """Walk a tool result; quarantine suspicious text fields and spotlight the rest."""
    quarantined: list[str] = []

    def walk(node: Any, ref: str = "") -> Any:
        if isinstance(node, dict):
            ref = str(node.get("chunk_id") or node.get("doc_id") or ref)
            return {k: walk(v, ref) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v, ref) for v in node]
        if isinstance(node, str):
            if injection_score(node) > 0:  # every string is scanned, titles and short ones included
                if (ref or node[:30]) not in quarantined:
                    quarantined.append(ref or node[:30])
                return "[QUARANTINED: possible prompt injection removed]"
            return f"<<untrusted_data>>{node}<</untrusted_data>>" if len(node) > 40 else node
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
