"""Step 3: the external tool. The LLM asks for it; our Python code runs it.

This is a small MOCK table. A real system would call a maintained code service.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from config import TOOL_TIMEOUT_SECONDS

ICD10 = {
    "E11.9": "Type 2 diabetes mellitus without complications",
    "E11.22": "Type 2 diabetes mellitus with diabetic chronic kidney disease",
    "N18.31": "Chronic kidney disease, stage 3a",
    "N18.32": "Chronic kidney disease, stage 3b",
    "I10": "Essential (primary) hypertension",
    "I50.22": "Chronic systolic (congestive) heart failure",
    "J44.9": "Chronic obstructive pulmonary disease, unspecified",
    "J44.1": "Chronic obstructive pulmonary disease with (acute) exacerbation",
    "G47.33": "Obstructive sleep apnea",
    "Z85.3": "Personal history of malignant neoplasm of breast",
}
SYNONYMS = {"ckd": "chronic kidney disease", "copd": "chronic obstructive pulmonary disease",
            "t2dm": "type 2 diabetes mellitus", "high blood pressure": "hypertension",
            "breast cancer": "malignant neoplasm of breast"}

# This description is what the LLM sees when it decides whether to call the tool.
TOOL_SPEC = [{
    "type": "function",
    "function": {
        "name": "lookup_icd10",
        "description": "Find ICD-10-CM codes for ONE confirmed diagnosis. "
                       "Call once per diagnosis, including stage or type if documented.",
        "parameters": {
            "type": "object",
            "properties": {"condition": {"type": "string",
                                         "description": "e.g. 'chronic kidney disease stage 3a'"}},
            "required": ["condition"],
            "additionalProperties": False,
        },
    },
}]


def lookup_icd10(condition):
    text = condition.lower()
    for short, full in SYNONYMS.items():
        text = re.sub(rf"\b{re.escape(short)}\b", full, text)
    wanted = set(re.findall(r"[a-z0-9]+", text)) - {"with", "of", "the", "and", "mellitus"}
    scored = []
    for code, name in ICD10.items():
        words = set(re.findall(r"[a-z0-9]+", name.lower()))
        share = len(wanted & words) / max(len(wanted), 1)
        if share >= 0.6:
            scored.append((share, -len(words), code))
    matches = [{"code": c, "description": ICD10[c]} for _, _, c in sorted(scored, reverse=True)[:3]]
    return {"condition": condition, "matches": matches}


def run_tool(name, arguments, simulate=""):
    """Run a tool safely. Problems are returned as data, so the service never crashes."""
    if name != "lookup_icd10":
        return {"error": f"Unknown tool: {name}"}
    condition = arguments.get("condition") if isinstance(arguments, dict) else None
    if not isinstance(condition, str) or not condition.strip():
        return {"error": "The tool needs a 'condition' written as text."}

    def work():
        if simulate == "tool_timeout":
            time.sleep(TOOL_TIMEOUT_SECONDS + 1)
        return lookup_icd10(condition)

    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(work).result(timeout=TOOL_TIMEOUT_SECONDS)
    except FutureTimeout:
        return {"error": f"lookup_icd10 timed out after {TOOL_TIMEOUT_SECONDS} seconds",
                "condition": condition}
    except Exception as e:
        return {"error": f"lookup_icd10 failed: {type(e).__name__}", "condition": condition}
    finally:
        pool.shutdown(wait=False)
