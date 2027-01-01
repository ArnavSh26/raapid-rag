# Task 1: Project Note

This service answers questions about clinical notes and policies using only 8 synthetic documents. It returns validated JSON with exact quotes, and it refuses when the documents do not support an answer. I used an AI assistant to help write the code and this note.

## Architecture

```
question -> remove identifiers -> search -> nothing relevant? refuse, no LLM call
         -> LLM can call lookup_icd10 (Python runs it, 3-second timeout)
         -> LLM writes JSON -> code checks schema, quotes, codes and numbers
         -> failed? send the exact errors back (2 retries at most), then refuse
         -> code sets the human-review flag -> final JSON
```

- **Chunking:** Documents are split at headings, because each section covers one topic. Sections over 120 words become windows with a 25-word overlap, so a fact on a boundary is not lost. Each chunk starts with the document title, so it always says which patient it describes. A document of any length becomes small chunks and only the best 5 reach the LLM, so the context window is not exceeded.
- **Search:** Embeddings (`bge-small-en-v1.5`, run locally) find similar meaning. BM25 finds exact words such as drug names. Reciprocal Rank Fusion combines both rankings.
- **Interface:** A web page and API (`api.py`), and a command line (`ask.py`).
- **Model:** `gpt-oss-120b` on Groq, with `gpt-oss-20b` as a backup.

## Prompt and reasoning design

The LLM works in two steps. First it decides whether a code lookup is needed. Then it writes the answer from the chunks and tool results. V1 was a short first draft that I did not score. V2 added rules for exact quotes, uncertain diagnoses and hidden instructions. Testing V2 led to V3:

| V2 problem found in testing | V3 change |
|---|---|
| Patient C received J44.9 and also J44.1 (flare-up), although the note says "no current flare-up" | Choose the one code whose full description matches the note |
| A code was missing after the model cited the tool as a document | Tool results are not sources; codes belong in `icd10_codes` |

## Grounding and guardrails

- Every quote must match its chunk word for word, apart from spacing and capitals.
- Every ICD-10 code must come from the lookup tool. Every number must appear in the sources or the question. A gender the notes do not state is rejected.
- If a question names a patient, other patients' notes are removed before search.
- A similarity below 0.55 causes a refusal without calling the LLM.
- One test document contains a hidden instruction to approve every diagnosis. The model did not follow it.
- Handled failures: empty search, tool timeout, malformed JSON, rate limit, and full LLM outage.

**Human in the loop:** A certified coder must confirm every suggested code before it reaches a chart or payer, because a real code can still be wrong for that patient. Refused, partial, and lower-confidence answers are also flagged.

**PHI:** The code removes phone numbers, emails, SSNs, dates of birth and record numbers before search. Logs store numbers only, never questions or answers. Real data would also need proper de-identification (my patterns miss names and addresses), a BAA with the LLM provider, encryption, access control, and debug printing turned off.

## Evaluation results

| Test | Passed | Repairs | Avg. time | Avg. cost |
|---|---|---|---|---|
| Prompt V2, 10 questions | 8/10 | 7 | 5.84 s | $0.0019 |
| Prompt V3, 10 questions, run twice | 10/10 both times | 7 each | 2.51 s (second run) | $0.0019 |
| Prompt V3, 3 held-out questions | 3/3 after a grader fix (first 2/3) | 2 | 2.29 s | $0.0016 |

- Search found the correct document for 7 of 7 answerable questions.
- The held-out failure was a grader error. The answer correctly said "500 mg", but used a special space that my text match did not recognise.
- All 7 repairs in each V3 run had one cause: the model did not repeat its citations inside the answer text. My code now adds them from the checked citations. I spot-checked this on one live question (2 calls, 0 repairs, 1.63 s, $0.0010), but have not rerun the full set since, because of the free daily limit.
- 23 offline tests use a fake LLM to check the failure handling.

## Cost and scale

At about $0.0019 per question, 5,000 questions a day would cost about $9.50 a day. One worker at 2.5 seconds each would need about 3.5 hours. At thousands of documents per day I would add a queue, parallel workers, a persistent vector database, and a paid rate limit.

## Known limitations

- The test set is small, and V3 was improved using the same 10 questions. The scores show that the design works, not that it is clinically accurate.
- The checks cover quotes, codes, numbers and gender, but other unsupported words could still pass. I added the gender check after an answer said "his eGFR", which the note does not support.
- Patient letters are read from the question text, which would not work for real names.
- The ICD-10 table has only 10 codes. The 0.55 cutoff was tested on one off-topic question.

## Productionizing inside RAAPID

1. Use a maintained ICD-10/HCC code service, and pass the patient ID as a required field.
2. Run in an approved private cloud, with single sign-on, role-based access and audit logs.
3. Build a test set labelled by certified coders, and run it before every prompt or model change.
4. Start in shadow mode: coders work as usual and suggestions are only compared.
5. Monitor refusals, repairs, coder overrides, cost and response time.
