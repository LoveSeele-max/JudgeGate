"""Send an ordered two-image judgment request to vLLM."""

import base64
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import httpx2

from judgegate.media.image_io import prepare_image
from judgegate.schemas import EvalSample, JudgeResult, Judgment, RequestAttempt, ToolEvidence


DEFAULT_PROMPT = (
    'Does the Test image preserve the identity of the main subject in Reference? '
    'Use visible subject details. Return JSON with a boolean "identity_preserved" '
    'and a short nonempty text field "evidence".'
)


@dataclass(frozen=True)
class JudgeConfig:
    dataset_root: Path
    model: str
    prompt: str
    image_max_edge: int = 768
    max_attempts: int = 3
    artifact_root: Path | None = None

    def __post_init__(self):
        if self.image_max_edge < 1 or self.max_attempts < 1:
            raise ValueError("image_max_edge and max_attempts must be positive")


@dataclass(frozen=True)
class JudgmentRequest:
    payload: dict
    summary: dict


class VllmJudge:
    def __init__(self, http: httpx2.Client):
        self.http = http

    def judge(self, sample: EvalSample, evidence: ToolEvidence, config: JudgeConfig) -> tuple[JudgeResult, dict]:
        request = self.prepare(sample, evidence, config)
        return self.send(sample.sample_id, request, config.max_attempts), request.summary

    @staticmethod
    def prepare(sample: EvalSample, evidence: ToolEvidence, config: JudgeConfig) -> JudgmentRequest:
        prompt = config.prompt
        attachments = [("Reference", sample.reference, config.dataset_root), ("Test", sample.test, config.dataset_root)]
        if evidence.crop_sheet is not None:
            if config.artifact_root is None:
                raise ValueError("missing artifact directory")
            attachments.append(("Crops: Reference on the left, Test on the right", evidence.crop_sheet, config.artifact_root))
            prompt += " Use the labeled crops to inspect the subjects while retaining the full images as context."
        if evidence.cosine_masked is not None:
            prompt += (
                f" DINOv2 cosine similarity after replacing the background with gray: {evidence.cosine_masked:.6f}."
                " Treat this number as supporting evidence and verify identity from the visible subject details."
            )
        content = [{"type": "text", "text": prompt}]
        images = []
        for role, source, root in attachments:
            data = prepare_image(root, source, config.image_max_edge)
            content.extend([
                {"type": "text", "text": role},
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(data).decode("ascii"),
                }},
            ])
            images.append({
                "role": role,
                "source_sha256": source.sha256,
                "sent_sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            })

        parameters = {
            "temperature": 0,
            "max_tokens": 768,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        payload = {"model": config.model, "messages": [{"role": "user", "content": content}], **parameters}
        summary = {"model": config.model, "prompt": prompt, "images": images, "parameters": parameters}
        return JudgmentRequest(payload=payload, summary=summary)

    def send(self, sample_id: str, request: JudgmentRequest, max_attempts: int) -> JudgeResult:
        attempts = []
        for index in range(max_attempts):
            attempt, judgment = self._send(request.payload)
            attempts.append(attempt)
            if judgment is not None:
                status = "PASS" if judgment.identity_preserved else "FAIL"
                return JudgeResult(sample_id=sample_id, status=status, judgment=judgment, attempts=attempts)

            retryable = attempt.error_kind in {"timeout", "network"} or (
                attempt.error_kind == "http"
                and attempt.status_code is not None
                and (attempt.status_code in {408, 429} or 500 <= attempt.status_code <= 599)
            )
            if not retryable or index + 1 == max_attempts:
                break
            time.sleep(0.5 * (2 ** index))

        return JudgeResult(sample_id=sample_id, status="ERROR", attempts=attempts)

    def _send(self, payload: dict) -> tuple[RequestAttempt, Judgment | None]:
        started = time.monotonic()
        attempt = RequestAttempt(elapsed_seconds=0)
        judgment = None
        try:
            response = self.http.post("chat/completions", json=payload)
            attempt.status_code = response.status_code
            attempt.raw_response = response.text
            response.raise_for_status()
            body = response.json()
            choice = body["choices"][0]
            attempt.response_id = body.get("id")
            attempt.usage = body.get("usage")
            attempt.finish_reason = choice.get("finish_reason")
            message = choice["message"]["content"]
            if isinstance(message, str):
                attempt.raw_response = message
            if attempt.finish_reason == "length":
                attempt.error_kind, attempt.error = "truncated", "output reached the token limit"
            elif attempt.finish_reason != "stop" or not isinstance(message, str):
                attempt.error_kind, attempt.error = "invalid_response", "missing or incomplete completion"
            else:
                try:
                    judgment = Judgment.model_validate_json(message)
                except ValueError as error:
                    attempt.error_kind, attempt.error = "invalid_json", str(error)
        except httpx2.TimeoutException as error:
            attempt.error_kind, attempt.error = "timeout", str(error)
        except httpx2.RequestError as error:
            attempt.error_kind, attempt.error = "network", str(error)
        except httpx2.HTTPStatusError as error:
            attempt.error_kind, attempt.error = "http", str(error)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            attempt.error_kind, attempt.error = "invalid_response", str(error)
        attempt.elapsed_seconds = round(time.monotonic() - started, 3)
        return attempt, judgment
