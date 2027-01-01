"""Talks to the LLM. Handles rate limits, timeouts, and switching to a backup model."""
import time

import openai

import config


class LLMUnavailable(Exception):
    """The LLM could not be reached, even after retries and the backup model."""


class BadModelOutput(Exception):
    """The LLM provider rejected what the model wrote (bad JSON or bad tool call)."""


class LLM:
    def __init__(self, client=None, sleep=time.sleep):
        if client is None:
            if not config.LLM_API_KEY or config.LLM_API_KEY.startswith("paste"):
                raise SystemExit("No API key. Copy .env.example to .env and paste your key in it.")
            client = openai.OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL,
                                   timeout=config.LLM_TIMEOUT_SECONDS, max_retries=0)
        self.client, self.sleep = client, sleep
        self.start_question()

    def start_question(self):
        self.calls = self.input_tokens = self.output_tokens = 0
        self.cost = 0.0
        self.model_used = config.LLM_MODEL

    def chat(self, messages, max_tokens, **options):
        problem = "unknown"
        models = [m for m in (config.LLM_MODEL, config.LLM_FALLBACK_MODEL) if m]
        for model in dict.fromkeys(models):
            for attempt in range(config.MAX_LLM_ATTEMPTS):
                try:
                    reply = self.client.chat.completions.create(
                        model=model, messages=messages, temperature=0,
                        max_tokens=max_tokens, **options)
                    self._count(model, reply.usage)
                    return reply.choices[0].message
                except openai.RateLimitError as e:
                    problem = "rate limit"
                    wait = self._retry_after(e, 2 ** attempt)
                    if wait > 60:          # daily limit reached: waiting will not help
                        break
                except (openai.APITimeoutError, openai.APIConnectionError,
                        openai.InternalServerError) as e:
                    problem, wait = type(e).__name__, 2 ** attempt
                except openai.BadRequestError as e:
                    text = str(e).lower()
                    if "json" in text or "tool" in text:
                        raise BadModelOutput(str(e)[:300]) from e
                    raise LLMUnavailable(f"bad request: {str(e)[:200]}") from e
                except openai.APIStatusError as e:   # wrong key, wrong model name...
                    problem = f"HTTP {e.status_code}"
                    break
                if attempt < config.MAX_LLM_ATTEMPTS - 1:
                    self.sleep(wait)
        raise LLMUnavailable(problem)

    @staticmethod
    def _retry_after(error, default):
        try:
            return float(error.response.headers.get("retry-after", default))
        except (TypeError, ValueError):
            return default

    def _count(self, model, usage):
        self.calls += 1
        self.model_used = model
        if usage:
            price_in, price_out = config.PRICES.get(model, (0, 0))
            self.input_tokens += usage.prompt_tokens
            self.output_tokens += usage.completion_tokens
            self.cost += (usage.prompt_tokens * price_in
                          + usage.completion_tokens * price_out) / 1_000_000
