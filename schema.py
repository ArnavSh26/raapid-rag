"""Step 4: the exact shape of the JSON. Anything else is rejected."""
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")   # unexpected fields are an error


class Citation(Strict):
    chunk_id: str
    quote: str          # exact words copied from that chunk; our code checks this


class IcdCode(Strict):
    code: str
    description: str


class ModelAnswer(Strict):
    """What the LLM must return."""
    status: Literal["answered", "partial", "refused"]
    answer: str
    citations: list[Citation]
    icd10_codes: list[IcdCode]
    confidence: Literal["high", "medium", "low"]
    missing_information: list[str]


class ToolCall(Strict):
    name: str
    arguments: dict
    result: dict


class Metrics(Strict):
    model: str
    prompt_version: str
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_seconds: float
    repairs: int
    best_similarity: float


class ServiceResponse(Strict):
    """What the service returns. Our code, not the LLM, sets the review fields."""
    question: str
    status: Literal["answered", "partial", "refused", "error"]
    answer: str
    citations: list[Citation]
    icd10_codes: list[IcdCode]
    confidence: Literal["high", "medium", "low"]
    missing_information: list[str]
    needs_human_review: bool
    review_reasons: list[str]
    tool_calls: list[ToolCall]
    metrics: Metrics
