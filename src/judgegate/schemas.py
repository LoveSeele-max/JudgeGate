"""Validated inference inputs and outputs."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)


class ImageRef(Record):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class EvalSample(Record):
    sample_id: str = Field(min_length=1)
    pair_id: str = Field(min_length=1)
    split: Literal["dev", "frozen_test"]
    reference: ImageRef
    test: ImageRef


class ToolEvidence(Record):
    crop_sheet: ImageRef | None = None
    cosine_raw: float | None = Field(default=None, ge=-1, le=1)
    cosine_masked: float | None = Field(default=None, ge=-1, le=1)


class Judgment(Record):
    identity_preserved: bool
    evidence: str = Field(min_length=1)


class RequestAttempt(Record):
    elapsed_seconds: float
    status_code: int | None = None
    response_id: str | None = None
    finish_reason: str | None = None
    usage: dict | None = None
    raw_response: str | None = None
    error_kind: Literal["timeout", "network", "http", "truncated", "invalid_response", "invalid_json"] | None = None
    error: str | None = None


class JudgeResult(Record):
    sample_id: str
    status: Literal["PASS", "FAIL", "ERROR"]
    judgment: Judgment | None = None
    attempts: list[RequestAttempt]


class RunMeta(Record):
    run_id: str
    arm: Literal["v1_direct"] = "v1_direct"
    split: Literal["dev"] = "dev"
    sample_id: str
    started_at: datetime
    model: str
    prompt: str
    image_max_edge: int
    max_attempts: int
    timeout_seconds: float
