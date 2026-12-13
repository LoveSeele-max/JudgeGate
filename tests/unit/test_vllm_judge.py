import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2
from PIL import Image

from judgegate.datasets.loader import load_inputs
from judgegate.llm.client import JudgeConfig, VllmJudge
from judgegate.pipeline.runner import cache_key
from judgegate.schemas import EvalSample, ToolEvidence


class VllmJudgeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        images = {}
        for role, color in (("reference", "red"), ("test", "blue")):
            filename = f"{role}.png"
            path = self.root / filename
            Image.new("RGB", (20, 10), color).save(path)
            images[role] = {"path": filename, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        self.row = {"sample_id": "sample1", "pair_id": "source1", "split": "dev", **images}
        self.sample = EvalSample.model_validate(self.row)
        self.config = JudgeConfig(self.root, "test-model", "Compare the two images.", image_max_edge=10)

    def judge(self, handler):
        with httpx2.Client(base_url="http://test.invalid/v1/", transport=httpx2.MockTransport(handler)) as client:
            return VllmJudge(client).judge(self.sample, ToolEvidence(), self.config)

    @staticmethod
    def completion(content, finish_reason="stop"):
        return httpx2.Response(200, json={
            "id": "response1",
            "choices": [{"finish_reason": finish_reason, "message": {"content": content}}],
        })

    def test_order_and_label_isolation(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return self.completion('{"identity_preserved":true,"evidence":"same subject"}')

        result, summary = self.judge(handler)
        (self.root / "labels_external.jsonl").write_text('{"sample_id":"sample1","binary_label":0}\n')
        labeled_result, labeled_summary = self.judge(handler)

        self.assertEqual((result.status, labeled_result.status), ("PASS", "PASS"))
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(summary, labeled_summary)
        content = requests[0]["messages"][0]["content"]
        self.assertEqual([content[1]["text"], content[3]["text"]], ["Reference", "Test"])
        self.assertTrue(all(content[i]["image_url"]["url"].startswith("data:image/png;base64,") for i in (2, 4)))
        self.assertNotIn("binary_label", json.dumps(requests[0]))
        self.assertNotIn("sample1", json.dumps(requests[0]))

    def test_loader_rejects_label_columns(self):
        path = self.root / "inputs.jsonl"
        path.write_text(json.dumps({**self.row, "binary_label": 1}) + "\n")
        with self.assertRaisesRegex(ValueError, "invalid inference record"):
            load_inputs(path)

    def test_transient_failures_are_recorded_and_retried(self):
        replies = iter([httpx2.Response(503, text="temporarily unavailable"), None])

        def handler(request):
            try:
                response = next(replies)
            except StopIteration:
                return self.completion('{"identity_preserved":false,"evidence":"different subject"}')
            if response is None:
                raise httpx2.ReadTimeout("timeout", request=request)
            return response

        with patch("judgegate.llm.client.time.sleep") as sleep:
            result, _ = self.judge(handler)
        self.assertEqual(result.status, "FAIL")
        self.assertEqual([attempt.error_kind for attempt in result.attempts], ["http", "timeout", None])
        self.assertEqual(sleep.call_count, 2)

    def test_invalid_or_truncated_output_is_saved_without_retry(self):
        for reply, finish_reason, expected in (
            ('{"identity_preserved":"yes","evidence":"x"}', "stop", "invalid_json"),
            ('{"identity_preserved":', "length", "truncated"),
        ):
            with self.subTest(finish_reason=finish_reason):
                result, _ = self.judge(lambda _: self.completion(reply, finish_reason))
                self.assertEqual(result.status, "ERROR")
                self.assertEqual(len(result.attempts), 1)
                self.assertEqual(result.attempts[0].error_kind, expected)
                self.assertEqual(result.attempts[0].raw_response, reply)

    def test_digest_mismatch_never_calls_service(self):
        (self.root / "test.png").write_bytes(b"unexpected image")
        with self.assertRaisesRegex(ValueError, "image digest mismatch"):
            self.judge(lambda _: self.fail("sent a request after a digest mismatch"))

    def test_swapping_images_changes_request_cache_key(self):
        swapped = self.sample.model_copy(update={"reference": self.sample.test, "test": self.sample.reference})
        first = VllmJudge.prepare(self.sample, ToolEvidence(), self.config)
        second = VllmJudge.prepare(swapped, ToolEvidence(), self.config)
        self.assertEqual(first.summary["images"][0]["sent_sha256"], second.summary["images"][1]["sent_sha256"])
        self.assertNotEqual(
            cache_key("http://test.invalid/v1", "model", first.payload),
            cache_key("http://test.invalid/v1", "model", second.payload),
        )
