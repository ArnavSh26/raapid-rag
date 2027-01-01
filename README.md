# Grounded Clinical Document Q&A

Answers questions using only a small set of clinical notes and policies. Every answer is JSON
with exact source quotes, and a human-review flag. All documents are synthetic.

**Read next:** [Project note](PROJECT_NOTE.md) | [Task 2 answers](TASK2_ANSWERS.md)

## How one question flows

```
question -> remove identifiers -> search documents -> nothing relevant? refuse, no LLM call
         -> LLM may call lookup_icd10 (our Python runs it)
         -> LLM writes JSON -> our code checks schema, quotes, and codes
         -> problems? send them back to the LLM (2 repairs at most), then refuse
         -> add confidence and human-review flags -> final JSON
```

## Setup

Windows (PowerShell):

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

Mac: use `python3 -m venv .venv`, `.venv/bin/python` and `cp` instead.
Paste a Groq API key (console.groq.com/keys) into `.env`.

## Run

```
python api.py                          # web page: open http://127.0.0.1:8000
python test_offline.py                 # our code, with a fake LLM: no key needed
python evaluate.py --retrieval-only    # search quality: no key needed
python ask.py "What stage was Patient A's kidney disease in September 2026?"
python evaluate.py                     # full scored test
python evaluate.py --prompt v1         # compare with an old prompt
python evaluate.py --holdout           # 3 questions not used to improve the prompt
```

(Use the `.venv` python shown above.) Failure demos: add `--simulate tool_timeout` or
`--simulate bad_json` to an `ask.py` command.

## Files

| File | Job |
|---|---|
| `config.py` | All settings |
| `privacy.py` | Removes phone numbers, dates of birth, record numbers |
| `chunker.py` | Splits documents into labelled chunks |
| `retriever.py` | Finds relevant chunks; never mixes patients |
| `tools.py` | Mock ICD-10 lookup, with a timeout |
| `schema.py` | The required JSON shape |
| `prompts.py` | Prompt v1, v2, v3, and why each changed |
| `llm.py` | Calls the model; retries and backup model |
| `service.py` | Joins all steps and checks the answer |
| `api.py`, `page.html` | Web page and API |
| `evaluate.py`, `eval/` | 10 scored questions, 3 held-out questions, results |
| `test_offline.py` | Failure tests |
