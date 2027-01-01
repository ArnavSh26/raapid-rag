# Task 2: Written Answers

## 1. Debug it

**What failed.** My JSON has an `answer` field and a `citations` field. The prompt also asked the model to repeat each citation inside the answer text. In testing, it filled `citations` correctly but left them out of the text. My validator rejected the reply and paid for a retry on all 7 answered questions.

**How I detected it.** Every response records a `repairs` count. The tests passed, but 7 repairs in 10 questions showed a hidden problem. Printing the rejected replies showed the cause.

**Immediate fix.** The citations were already checked, so my code now adds them to the text. One live check then needed 2 calls and no repair.

**Design flaw.** I asked the model for the same fact in two places, so the two could disagree. A better schema is a list of statements, each with its own citation, and code builds the text from it. Production should also alert on the retry rate.

**Other malformed replies.** Cut-off JSON and unexpected fields are caught by Pydantic, which forbids extra fields. The exact error goes back to the model. After two failed retries, the service refuses.

## 2. RAG vs. long-context vs. fine-tuning

- **RAG is my default for HCC coding.** Coders need to see the evidence, guidelines change every year, and updating a document is easier than retraining a model. Its main risk is missing a passage.
- **Long-context fits one patient's full chart,** when evidence is spread over many visits and missing a passage is costly. It costs more, and details in long text can be overlooked.
- **Fine-tuning fits stable behaviour,** such as output format or recognising how clinicians phrase conditions. I would not use it to store coding rules, because they change and the model cannot cite them.

**What would change my choice:** At low volume I would start with long-context because it is simpler; at high volume, RAG controls cost. If RAG missed too many conditions, I would read the whole chart in sections. With thousands of coder-verified examples and an error that prompts cannot fix, I would fine-tune a smaller model and keep RAG for evidence.

## 3. Cost and latency estimate

**Assumptions:** `gpt-oss-120b` on Groq at $0.33 per million input tokens and $0.71 per million output tokens, about 500 tokens per second. Each document uses 2,500 input tokens (2,000 context + 500 for prompt, schema and tool result) and 500 output tokens.

| 50,000 documents a month | Tokens | Cost |
|---|---|---|
| Input | 125 million | $41.25 |
| Output | 25 million | $17.75 |
| **Total: one LLM call, tool run by code** | | **about $59** |
| If the LLM also decides when to use the tool (one extra call: 2,700 in, 100 out) | +140 million | **about $107** |

**Latency:** About 1 second to generate, plus about 1 second for network, input and tool: roughly 2 seconds per document. One worker would need about 28 hours a month.

**Highest-leverage change:** Use fewer LLM calls per document. If every chart needs the same lookup, code can run it without asking the LLM, which saves about 45% here ($107 to $59). The model still sees the same evidence, but I would confirm accuracy with the evaluation set.

## 4. Failure-mode audit

My Task 1 flow: search, optional ICD-10 lookup, JSON answer, code checks, human-review flag.

| Failure | Example | Control |
|---|---|---|
| **A real code that is wrong for the patient** | V2 returned J44.1 (flare-up) when the note said there was none. It passed every automatic check | Certified coder approval for every code. Next: a rule that compares stage, type and severity with the quote |
| **Evidence from the wrong patient** | A similar note for another patient ranks highly | Filter by patient before search (built). Next: require a patient ID from the system, not from the question text |
| **LLM or tool is slow or unavailable** | Rate limit during a large batch | Timeout, limited retries, backup model, and an `error` response that goes to review (built). Next: a queue, so no chart is lost |

## 5. Evaluation approach

1. **Build the reference set.** Two certified coders review each chart independently, and a senior coder settles disagreements. How often they agree is a realistic target for the system.
2. **Measure correctness per HCC.** Precision asks how many suggested codes were right. Recall asks how many supported codes were found. Both matter: an unsupported code is a compliance risk, and a missed code under-reports risk.
3. **Measure hallucination separately.** I would count codes with no supporting quote, quotes not in the chart, and quotes that are real but do not support the code. Software can check the first two. The third needs a coder.
4. **Test hard cases on purpose:** denied, historical and suspected conditions, conflicting notes, and the wrong patient.
5. **Keep measuring after launch.** Track coder overrides, and review a random sample that includes high-confidence answers.

## 6. Deployment call

**I would not deploy it as-is for real users or real data.** It has only 13 test questions, a 10-code mock table, basic identifier removal, no login, and no BAA with the LLM provider. A demo with synthetic data is fine tomorrow.

**How I would deploy that demo:**
- **Hosting:** Package the existing API (`api.py`) in a container, in RAAPID's private cloud.
- **Access:** Company single sign-on, a small list of users, and API keys in a secrets manager.
- **Monitoring:** Track errors, refusals, repairs, response time and cost, with no patient text in logs.
- **Rollback:** Version the code, prompt and model together. Keep the previous version ready, plus a switch that turns the AI off.

**Before real data:** a compliance and security review, a signed BAA, proper de-identification, a maintained code service, and a coder-labelled test set with an agreed pass mark. Then shadow mode, where coders do not act on suggestions, followed by a small pilot.
