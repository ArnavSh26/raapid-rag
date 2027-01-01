"""The full flow: clean -> search -> tool -> answer -> check -> JSON."""
import json
import re
import sys
import time

from pydantic import ValidationError

import config
from chunker import load_chunks
from llm import LLM, BadModelOutput, LLMUnavailable
from privacy import redact
from prompts import ANSWER_PROMPTS, TOOL_PROMPT, user_message
from retriever import Retriever
from schema import Metrics, ModelAnswer, ServiceResponse
from tools import TOOL_SPEC, run_tool

ANSWER_FORMAT = {"type": "json_schema",
                 "json_schema": {"name": "answer", "strict": True,
                                 "schema": ModelAnswer.model_json_schema()}}


def clean(text):
    """Ignore differences in spacing, capitals, curly quotes and special hyphens."""
    text = text.replace("\u2019", "'").replace("\u2011", "-")
    return " ".join(text.lower().split())


def parse_answer(raw):
    """Turn the LLM's text into a checked object. Raises ValidationError if it is wrong."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip())
    answer = ModelAnswer.model_validate_json(text)
    # Some models write citations with these special brackets. Same meaning, so just convert.
    answer.answer = answer.answer.replace("\u3010", "[").replace("\u3011", "]")
    return answer


def find_ids(text):
    """Chunk ids written inside square brackets: [note#1] or [note#1, note#2]."""
    return {i for group in re.findall(r"\[([^\]]*)\]", text)
            for i in re.findall(r"[\w-]+#\d+", group)}


def find_numbers(text):
    """All numbers in a text, ignoring chunk ids, ICD codes and the name 'ICD-10'."""
    text = re.sub(r"\[[^\]]*#\d+[^\]]*\]", " ", text.replace("\u2011", "-"))
    text = re.sub(r"ICD-10|\b[A-Z]\d{2}(\.\d{1,4})?\b", " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)            # 1,000 -> 1000
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}


def grounding_problems(answer, chunks, tool_calls, question=""):
    """Valid JSON can still be untrue, so compare every claim of evidence with the source."""
    problems = []
    by_id = {c.id: c for c in chunks}
    for c in answer.citations:
        if c.chunk_id not in by_id:
            problems.append(f"Citation {c.chunk_id} is not one of the provided chunks.")
        elif len(clean(c.quote)) < 8 or clean(c.quote) not in clean(by_id[c.chunk_id].text):
            problems.append(f"The quote for {c.chunk_id} is not an exact copy of its text.")

    inline = find_ids(answer.answer)
    cited = {c.chunk_id for c in answer.citations}
    if answer.status == "refused":
        if answer.icd10_codes:
            problems.append("A refused answer must not contain codes.")
    else:
        if not cited:
            problems.append("The answer has no citations.")
        if inline - cited:
            problems.append(f"These ids are in the answer but not in citations: {inline - cited}")

    from_tool = {m["code"] for t in tool_calls for m in t["result"].get("matches", [])}
    for item in answer.icd10_codes:
        if item.code not in from_tool:
            problems.append(f"Code {item.code} did not come from the lookup tool.")
    context = " ".join(c.text for c in chunks)
    # A wrong dose or lab value is dangerous, so every number must exist in the sources.
    extra = find_numbers(answer.answer) - find_numbers(context) - find_numbers(question)
    words = set(re.findall(r"[a-z]+", clean(answer.answer)))
    pronouns = (words & {"he", "she", "his", "her", "him", "hers"}) - set(
        re.findall(r"[a-z]+", clean(context)))
    if pronouns:
        problems.append(f"The context does not state the patient's gender. Write 'the patient' "
                        f"instead of {sorted(pronouns)}.")
    if extra:
        problems.append(f"These numbers are not in the context, remove them: {sorted(extra)}")
    for code in set(re.findall(r"\b[A-Z]\d{2}\.\d{1,4}\b", answer.answer)):
        if code not in from_tool and code not in context:
            problems.append(f"Code {code} in the answer text did not come from the lookup tool.")
        elif code in from_tool and not answer.icd10_codes and answer.status != "refused":
            problems.append(f"Code {code} is in the answer text but icd10_codes is empty.")
    return problems


class Service:
    def __init__(self, retriever=None, llm=None):
        self.retriever = retriever or Retriever(load_chunks())
        self.llm = llm or LLM()

    def ask(self, question, prompt_version="v3", simulate=""):
        start = time.perf_counter()
        self.llm.start_question()
        question = redact(question.strip())
        state = {"repairs": 0, "tools": [], "similarity": 0.0}

        try:
            chunks, state["similarity"], reason = self.retriever.search(question)
            if not chunks:                                   # failure mode: empty retrieval
                answer = self._empty("I cannot answer this from the provided documents.", reason)
            else:
                state["tools"] = self._use_tools(question, chunks, simulate)
                answer = self._write_answer(question, chunks, state, prompt_version, simulate)
            status = answer.status
        except LLMUnavailable as e:                          # failure mode: LLM is down
            answer = self._empty("The service is temporarily unavailable.", f"LLM problem: {e}")
            status = "error"
        return self._finish(question, answer, status, state, prompt_version, start)

    # ---------- tool loop ----------
    def _use_tools(self, question, chunks, simulate):
        messages = [{"role": "system", "content": TOOL_PROMPT},
                    {"role": "user", "content": user_message(question, chunks)}]
        done = []
        for _ in range(config.MAX_TOOL_ROUNDS):
            try:
                reply = self.llm.chat(messages, max_tokens=600, tools=TOOL_SPEC)
            except BadModelOutput as e:
                done.append({"name": "lookup_icd10", "arguments": {},
                             "result": {"error": f"The model wrote a bad tool call: {e}"}})
                break
            if not reply.tool_calls:
                break
            messages.append({"role": "assistant", "content": reply.content or "",
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name,
                                                          "arguments": c.function.arguments}}
                                            for c in reply.tool_calls]})
            for call in reply.tool_calls:
                try:
                    arguments = json.loads(call.function.arguments)
                except json.JSONDecodeError:
                    arguments = {}
                if not isinstance(arguments, dict):
                    arguments = {}
                result = run_tool(call.function.name, arguments, simulate)
                done.append({"name": call.function.name, "arguments": arguments,
                             "result": result})
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": json.dumps(result)})
        return done

    # ---------- answer, check, repair ----------
    def _write_answer(self, question, chunks, state, prompt_version, simulate):
        first = [{"role": "system", "content": ANSWER_PROMPTS[prompt_version]},
                 {"role": "user", "content": user_message(question, chunks, state["tools"])}]
        messages = first
        for attempt in range(config.MAX_ANSWER_ATTEMPTS):
            state["repairs"] = attempt
            raw = ""
            try:
                raw = self.llm.chat(messages, max_tokens=1500,
                                    response_format=ANSWER_FORMAT).content or ""
                if simulate == "bad_json" and attempt == 0:
                    raw = raw[:len(raw) // 2]                # pretend the reply was cut off
                answer = parse_answer(raw)
                problems = grounding_problems(answer, chunks, state["tools"], question)
            except BadModelOutput as e:
                problems = [str(e)]
            except ValidationError as e:
                problems = [f"{'.'.join(map(str, x['loc'])) or 'JSON'}: {x['msg']}"
                            for x in e.errors()[:5]]
            if not problems:
                names = {m["code"]: m["description"] for t in state["tools"]
                         for m in t["result"].get("matches", [])}
                # The model often forgets to repeat its citations inside the answer text.
                # They are already checked, so add them here instead of paying for a retry.
                if answer.citations and not find_ids(answer.answer):
                    ids = dict.fromkeys(c.chunk_id for c in answer.citations)
                    answer.answer += f" [{', '.join(ids)}]"
                for item in answer.icd10_codes:      # use the tool's wording, not the LLM's
                    item.description = names[item.code]
                return answer
            state.setdefault("problems", []).extend(problems)
            if config.DEBUG:
                print("  Repair needed:", problems, "\n    Rejected reply:", raw[:300], file=sys.stderr)
            # Repair: show the model its own reply and exactly what was wrong with it.
            messages = first + [
                {"role": "assistant", "content": raw or "(no valid reply)"},
                {"role": "user", "content": "Your reply was rejected:\n- " + "\n- ".join(problems)
                 + "\nReturn a corrected, complete JSON object."}]
        return self._empty("I could not produce an answer that passed the safety checks.",
                           "Checks failed: " + "; ".join(problems))

    @staticmethod
    def _empty(text, reason):
        return ModelAnswer(status="refused", answer=text, citations=[], icd10_codes=[],
                           confidence="low", missing_information=[reason])

    # ---------- final response ----------
    def _finish(self, question, answer, status, state, prompt_version, start):
        confidence = answer.confidence
        missing = list(answer.missing_information)
        reasons = []
        tool_errors = [t["result"]["error"] for t in state["tools"] if "error" in t["result"]]
        if tool_errors:
            confidence = "low"
            missing += [e for e in tool_errors if e not in missing]
            reasons.append("A tool failed, so codes may be missing.")
        if status != "answered":
            confidence = "low" if status != "partial" else confidence
            reasons.append(f"Status is '{status}'.")
        if answer.icd10_codes:
            reasons.append("Suggested codes must be confirmed by a certified coder.")
        if confidence != "high":
            reasons.append(f"Confidence is {confidence}.")
        if missing:
            reasons.append("Some information is missing.")

        response = ServiceResponse(
            question=question, status=status, answer=answer.answer, citations=answer.citations,
            icd10_codes=answer.icd10_codes, confidence=confidence, missing_information=missing,
            needs_human_review=bool(reasons), review_reasons=reasons, tool_calls=state["tools"],
            metrics=Metrics(
                model=self.llm.model_used if self.llm.calls else "none",
                prompt_version=prompt_version, llm_calls=self.llm.calls,
                input_tokens=self.llm.input_tokens, output_tokens=self.llm.output_tokens,
                cost_usd=round(self.llm.cost, 6),
                latency_seconds=round(time.perf_counter() - start, 2),
                repairs=state["repairs"], best_similarity=round(state["similarity"], 3)))
        self._log(response, state.get("problems", []))
        return response

    @staticmethod
    def _log(response, problems):
        """Log numbers only, never the question or answer, because they could contain PHI."""
        config.LOG_FILE.parent.mkdir(exist_ok=True)
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": response.status,
               "review": response.needs_human_review, "rejected_checks": len(problems),
               **response.metrics.model_dump()}
        with open(config.LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
