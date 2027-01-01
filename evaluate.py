"""Run the test questions and score the service.

python evaluate.py --retrieval-only    checks search only: free, no API key needed
python evaluate.py                     full test of the newest prompt (about 25 LLM calls)
python evaluate.py --prompt v1         same test with an old prompt, to compare
python evaluate.py --holdout           3 extra questions that were NOT used to improve the prompt
"""
import argparse
import json
import sys
import time

import config
from chunker import load_chunks
from retriever import Retriever
from schema import ServiceResponse
from service import Service, clean


def check(q, r):
    """Return a list of failures. An empty list means the question passed."""
    fails = []
    # The model sometimes writes special spaces and hyphens that look normal but do not match.
    text = clean(r.answer)
    if r.status not in q["status"]:
        fails.append(f"status was {r.status}, expected {q['status']}")
    cited = {c.chunk_id.split("#")[0] for c in r.citations}
    for source in q.get("sources", []):
        if source not in cited:
            fails.append(f"did not cite {source}")
    for word in q.get("must_include", []):
        if word.lower() not in text:
            fails.append(f"answer is missing '{word}'")
    options = q.get("must_include_any", [])
    if options and not any(o in text for o in options):
        fails.append("answer does not state the expected conclusion")
    for word in q.get("must_not_include", []):
        if word.lower() in text:
            fails.append(f"answer contains forbidden text '{word}'")
    if "codes" in q and sorted(c.code for c in r.icd10_codes) != sorted(q["codes"]):
        fails.append(f"codes were {[c.code for c in r.icd10_codes]}, expected {q['codes']}")
    if q.get("tool") and not r.tool_calls:
        fails.append("the tool was not called")
    return fails


def test_retrieval(questions, retriever):
    found = total = 0
    print(f"{'similarity':>10}  result    question")
    for q in questions:
        chunks, best, _ = retriever.search(q["question"])
        got = {c.source.removesuffix(".md") for c in chunks}
        if q.get("sources"):
            total += 1
            ok = set(q["sources"]) <= got
            found += ok
            result = "FOUND" if ok else "MISSED"
        else:
            result = "blocked" if not chunks else "to LLM"   # the LLM must then refuse
        print(f"{best:10.3f}  {result:8}  {q['question']}")
    print(f"\nCorrect document found in top {config.TOP_K}: {found}/{total}")

    off_topic = json.loads(config.EVAL_FILE.with_name("off_topic.json").read_text(encoding="utf-8"))
    print(f"\nOff-topic questions (should score below {config.MIN_SIMILARITY}):")
    blocked = 0
    for question in off_topic:
        chunks, best, _ = retriever.search(question)
        blocked += not chunks
        print(f"{best:10.3f}  {'blocked' if not chunks else 'to LLM':8}  {question}")
    print(f"\nBlocked before the LLM: {blocked}/{len(off_topic)}")


def result_file(args):
    name = f"results_{args.prompt}{'_holdout' if args.holdout else ''}.json"
    return config.EVAL_FILE.parent / name


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--prompt", choices=["v1", "v2", "v3"], default="v3")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--rescore", action="store_true",
                        help="grade saved answers again, without calling the LLM")
    parser.add_argument("--pause", type=float, default=25,
                        help="seconds between questions, to stay under the free rate limit")
    args = parser.parse_args()
    file = config.EVAL_FILE.with_name("holdout.json") if args.holdout else config.EVAL_FILE
    questions = json.loads(file.read_text(encoding="utf-8"))
    if args.rescore:
        saved = json.loads(result_file(args).read_text(encoding="utf-8"))
        for q, row in zip(questions, saved["rows"]):
            r = ServiceResponse(**row["response"])
            fails = check(q, r)
            print(f"{'PASS' if not fails else 'FAIL'}  {q['id']:26} {'; '.join(fails)}")
            if not row["passed"]:
                print(f"      (failed before) Answer: {r.answer}")
        return None
    retriever = Retriever(load_chunks())
    if args.retrieval_only:
        return test_retrieval(questions, retriever)

    service, rows = Service(retriever), []
    for n, q in enumerate(questions):
        r = service.ask(q["question"], args.prompt)
        fails = check(q, r)
        rows.append({"id": q["id"], "passed": not fails, "failures": fails,
                     "response": r.model_dump()})
        print(f"{'PASS' if not fails else 'FAIL'}  {q['id']:26} {'; '.join(fails)}", flush=True)
        if n < len(questions) - 1 and r.metrics.llm_calls:
            time.sleep(args.pause)

    m = [r["response"]["metrics"] for r in rows if r["response"]["metrics"]["llm_calls"]]
    n = max(len(m), 1)
    summary = {
        "prompt": args.prompt,
        "passed": f"{sum(r['passed'] for r in rows)}/{len(rows)}",
        "avg_latency_seconds": round(sum(x["latency_seconds"] for x in m) / n, 2),
        "avg_input_tokens": round(sum(x["input_tokens"] for x in m) / n),
        "avg_output_tokens": round(sum(x["output_tokens"] for x in m) / n),
        "avg_cost_usd": round(sum(x["cost_usd"] for x in m) / n, 6),
        "total_llm_calls": sum(x["llm_calls"] for x in m),
        "total_repairs": sum(x["repairs"] for x in m),
        "models_used": sorted({x["model"] for x in m}),
    }
    print("\n" + json.dumps(summary, indent=2))
    out = result_file(args)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
