"""Tests with a FAKE LLM and FAKE embeddings: free, fast, and no API key needed.

They prove that our own code handles failures. They do not measure the real model.
Run: python test_offline.py
"""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import openai

import config
import retriever as retriever_module
from chunker import load_chunks, split_long
from llm import LLM
from privacy import redact
from retriever import Retriever, tokenize
from service import Service
from tools import lookup_icd10

config.LOG_FILE = Path(tempfile.mkdtemp()) / "logs" / "runs.jsonl"


class FakeEmbedder:
    """Counts shared words. Good enough to test our code, not search quality."""
    def __init__(self, chunks):
        self.vocab = {w: i for i, w in enumerate(sorted({w for c in chunks for w in tokenize(c.text)}))}

    def _vector(self, text):
        v = np.zeros(len(self.vocab) + 1)
        for w in tokenize(text):
            v[self.vocab.get(w, -1)] += 1
        v[-1] = 0
        return v / (np.linalg.norm(v) or 1)

    def documents(self, texts):
        return np.array([self._vector(t) for t in texts])

    def query(self, text):
        return self._vector(text)


class FakeClient:
    """Returns prepared replies in order. A reply that is an Exception is raised."""
    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return NS(choices=[NS(message=reply)], usage=NS(prompt_tokens=1000, completion_tokens=100))


def text(content):
    return NS(content=content, tool_calls=None)


def tool(condition):
    return NS(content=None, tool_calls=[NS(id="1", function=NS(
        name="lookup_icd10", arguments=json.dumps({"condition": condition})))])


def answer(**changes):
    base = {"status": "answered", "confidence": "high", "missing_information": [],
            "answer": "Patient B has chronic systolic heart failure [note_patient_b_cardiology#3].",
            "citations": [{"chunk_id": "note_patient_b_cardiology#3",
                           "quote": "Chronic systolic heart failure, stable."}],
            "icd10_codes": []}
    return text(json.dumps({**base, **changes}))


class FakeRateLimit(openai.RateLimitError):
    def __init__(self, wait):
        Exception.__init__(self, "slow down")
        self.response = NS(headers={"retry-after": wait})


def rate_limit(wait="1"):
    return FakeRateLimit(wait)


CHUNKS = load_chunks()
retriever_module.MIN_SIMILARITY = 0.05      # the fake embedder uses another scale
RETRIEVER = Retriever(CHUNKS, FakeEmbedder(CHUNKS))
HEART = "What heart failure diagnosis does Patient B have?"


def run(*replies, question=HEART, **kw):
    client = FakeClient(*replies)
    result = Service(RETRIEVER, LLM(client, sleep=lambda s: None)).ask(question, **kw)
    return result, client


def test_normal_answer():
    r, _ = run(text("NO_TOOL"), answer())
    assert r.status == "answered" and not r.needs_human_review and r.metrics.repairs == 0


def test_tool_code_is_used_and_sent_to_human():
    code = [{"code": "I50.22", "description": "Chronic systolic heart failure"}]
    r, _ = run(tool("chronic systolic heart failure"), text("DONE"), answer(icd10_codes=code))
    assert r.icd10_codes[0].code == "I50.22" and r.needs_human_review
    assert "congestive" in r.icd10_codes[0].description      # wording comes from the tool


def test_invented_code_is_rejected():
    code = [{"code": "I50.99", "description": "made up"}]
    r, _ = run(text("NO_TOOL"), *[answer(icd10_codes=code)] * 3)
    assert r.status == "refused" and not r.icd10_codes


def test_invented_quote_is_repaired():
    bad = answer(citations=[{"chunk_id": "note_patient_b_cardiology#3", "quote": "Patient has diabetes"}])
    r, client = run(text("NO_TOOL"), bad, answer())
    assert r.status == "answered" and r.metrics.repairs == 1
    assert "not an exact copy" in client.requests[-1]["messages"][-1]["content"]


def test_cut_off_json_is_repaired():
    r, _ = run(text("NO_TOOL"), answer(), answer(), simulate="bad_json")
    assert r.status == "answered" and r.metrics.repairs == 1


def test_special_brackets_and_lists_are_accepted():
    for style in ("\u3010{}\u3011", "[{}, {}]"):
        ref = style.replace("{}", "note_patient_b_cardiology#3")
        r, _ = run(text("NO_TOOL"), answer(answer=f"Chronic systolic heart failure {ref}."))
        assert r.status == "answered" and r.metrics.repairs == 0


def test_code_missing_from_list_is_repaired():
    words = "The code is I50.22 [note_patient_b_cardiology#3]."
    code = [{"code": "I50.22", "description": "x"}]
    r, _ = run(tool("chronic systolic heart failure"), text("DONE"),
               answer(answer=words), answer(answer=words, icd10_codes=code))
    assert r.metrics.repairs == 1 and r.icd10_codes


def test_missing_inline_ids_are_added_without_retry():
    r, _ = run(text("NO_TOOL"), answer(answer="Chronic systolic heart failure."))
    assert r.answer.endswith("[note_patient_b_cardiology#3]") and r.metrics.repairs == 0


def test_invented_number_is_rejected():
    ok = "Carvedilol 12.5\u202fmg twice daily; ICD\u201110 note of May 6, 2026."
    r, _ = run(text("NO_TOOL"), answer(answer=ok.replace("12.5", "25")), answer(answer=ok))
    assert r.metrics.repairs == 1 and "12.5" in r.answer


def test_unexpected_field_is_rejected():
    r, _ = run(text("NO_TOOL"), answer(extra_field="surprise"), answer())
    assert r.metrics.repairs == 1


def test_tool_timeout_is_flagged():
    r, _ = run(tool("heart failure"), text("DONE"), answer(), simulate="tool_timeout")
    assert r.confidence == "low" and r.needs_human_review and "timed out" in str(r.missing_information)


def test_rate_limit_is_retried():
    r, _ = run(rate_limit(), text("NO_TOOL"), answer())
    assert r.status == "answered"


def test_daily_limit_uses_backup_model():
    r, client = run(rate_limit("3600"), text("NO_TOOL"), rate_limit("3600"), answer())
    assert r.status == "answered" and client.requests[1]["model"] == config.LLM_FALLBACK_MODEL


def test_total_outage_returns_error_json():
    r, _ = run(*[rate_limit()] * 6)
    assert r.status == "error" and r.needs_human_review


def test_unknown_patient_never_reaches_llm():
    r, client = run(question="What medication does Patient Z take?")
    assert r.status == "refused" and not client.requests


def test_off_topic_never_reaches_llm():
    r, client = run(question="Capital of France?")
    assert r.status == "refused" and not client.requests


def test_patients_are_never_mixed():
    for p in "ABC":
        chunks, _, _ = RETRIEVER.search(f"What is the assessment for Patient {p}?")
        assert chunks and {c.patient for c in chunks} <= {p, ""}


def test_lowercase_patient_ids():
    for question, expected in [("what does patient b take?", {"B", ""}),
                               ("is a patient a smoker?", {"A", "B", "C", ""})]:
        chunks, _, _ = RETRIEVER.search(question, top_k=99)
        assert {c.patient for c in chunks} == expected, question


def test_two_patients_can_be_compared():
    for question in ("Compare the diagnoses of Patients A and B", "Is Patient A or Patient B sicker?"):
        chunks, _, _ = RETRIEVER.search(question)
        assert {"A", "B"} <= {c.patient for c in chunks} <= {"A", "B", ""}, question
    chunks, _, reason = RETRIEVER.search("Compare Patient A, B and Z")
    assert not chunks and "Z" in reason


def test_invented_gender_is_rejected():
    r, _ = run(text("NO_TOOL"), answer(answer="His chronic systolic heart failure is stable."), answer())
    assert r.metrics.repairs == 1


def test_identifiers_are_removed():
    assert "100200" not in redact("MRN: 100200") and "1958" not in redact("DOB: 04/11/1958")
    assert not any("555-010" in c.text or "100200" in c.text for c in CHUNKS)


def test_long_text_is_split_with_overlap():
    words = [str(i) for i in range(1000)]
    pieces = split_long(" ".join(words), 120, 25)
    assert all(len(p.split()) <= 120 for p in pieces)
    assert pieces[0].split()[-25:] == pieces[1].split()[:25]
    assert {w for p in pieces for w in p.split()} == set(words)


def test_icd_lookup():
    for condition, code in [("CKD stage 3a", "N18.31"), ("chronic kidney disease stage 3b", "N18.32"),
                            ("type 2 diabetes with diabetic chronic kidney disease", "E11.22"),
                            ("COPD", "J44.9"), ("chronic systolic heart failure", "I50.22"),
                            ("type 2 diabetes", "E11.9"), ("hypertension", "I10")]:
        got = lookup_icd10(condition)["matches"]
        assert got and got[0]["code"] == code, (condition, got)
    assert lookup_icd10("broken arm")["matches"] == []


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, function in tests:
        try:
            function()
            print(f"PASS  {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__} {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(bool(failed))
