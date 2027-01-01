"""Remove obvious personal identifiers before text is searched or sent to the LLM.

This is a demo. Simple patterns miss names and addresses, so real patient data
would need a proper de-identification service and a signed BAA with the LLM vendor.
"""
import re

PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b\d{3}[-. ]\d{3}[-. ]\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"\bMRN:?\s*\d+", re.I), "MRN: [REMOVED]"),
    (re.compile(r"\bDOB:?\s*[\d/-]+", re.I), "DOB: [REMOVED]"),
]


def redact(text):
    for pattern, label in PATTERNS:
        text = pattern.sub(label, text)
    return text
