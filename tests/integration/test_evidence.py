import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from judgegate.pipeline.evidence import digest, dino_fingerprint
from judgegate.pipeline.runner import begin_run, execute_run
from judgegate.schemas import JudgeResult, Judgment, RequestAttempt
from judgegate.storage.repository import open_database
from judgegate.tools.fg_segment import foreground


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        indexes = self.root / "indexes" / "dev"
        indexes.mkdir(parents=True)
        row = {"sample_id": "sample", "pair_id": "source", "split": "dev"}
        for role, color in (("reference", "red"), ("test", "blue")):
            path = self.root / f"{role}.png"
            Image.new("RGB", (64, 64), color).save(path)
            row[role] = {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        (indexes / "inputs.jsonl").write_text(json.dumps(row) + "\n")
        weights = self.root / "rmbg.onnx"
        weights.write_bytes(b"fixture")
        dino = self.root / "dino"
        dino.mkdir()
        for name in ("config.json", "model.safetensors"):
            (dino / name).write_bytes(b"fixture")
        self.options = {
            "rmbg_weights": str(weights), "rmbg_sha256": digest(weights), "threshold": 0.5,
            "crop_padding": 0.1, "dino_weights": str(dino),
            "dino_sha256": dino_fingerprint(dino), "background_gray": 127,
        }
        self.db = self.enterContext(open_database(self.root / "db" / "temporary.sqlite"))
        self.rmbg = self.enterContext(patch("judgegate.pipeline.evidence.Rmbg"))
        self.dino = self.enterContext(patch("judgegate.pipeline.evidence.DinoMetric"))
        self.send = self.enterContext(patch("judgegate.pipeline.runner.VllmJudge.send"))
        self.rmbg.return_value.segment.side_effect = self.valid_mask
        self.dino.return_value.compare.return_value = {"cosine_raw": 0.1, "cosine_masked": 0.5, "cosine_delta": 0.4}
        self.send.return_value = JudgeResult(
            sample_id="sample", status="PASS", judgment=Judgment(identity_preserved=True, evidence="fixture"),
            attempts=[RequestAttempt(elapsed_seconds=0)],
        )

    @staticmethod
    def valid_mask(image, threshold):
        scores = np.zeros((64, 64))
        scores[18:50, 18:50] = 1
        return foreground(scores, image.size, threshold)

    def evaluate(self, *, arm="v4_crop_metric", prompt="Compare", **changes):
        options = {**self.options, **changes}
        if arm == "v3_crop_only":
            options = {key: value for key, value in options.items() if not key.startswith("dino_")}
        run = begin_run(
            self.db, data=self.root, endpoint="http://test.invalid/v1", model="fixture",
            deployment="fixture", prompt=prompt, limit=1, arm=arm, tools=options,
        )
        summary = execute_run(self.db, self.root, run)
        (request,) = self.db.execute("SELECT request FROM run_results WHERE run_id = ?", (run,)).fetchone()
        return summary, json.loads(request)

    def test_tool_and_vlm_cache_invalidation(self):
        self.evaluate(arm="v3_crop_only")
        _, v4 = self.evaluate()
        self.assertTrue(v4["tools"]["crop"]["cache_hit"])
        cached, _ = self.evaluate()
        self.assertEqual((cached["requests"], cached["cache_hits"]), (0, 1))
        changed, trace = self.evaluate(prompt="Compare shape and color")
        self.assertEqual(changed["requests"], 1)
        self.assertTrue(trace["tools"]["metric"]["cache_hit"])
        _, padded = self.evaluate(crop_padding=0.3)
        self.assertTrue(padded["tools"]["reference"]["cache_hit"])
        self.assertFalse(padded["tools"]["crop"]["cache_hit"])
        self.assertFalse(padded["tools"]["metric"]["cache_hit"])
        self.assertEqual(self.rmbg.return_value.segment.call_count, 2)
        self.assertEqual(self.dino.return_value.compare.call_count, 2)

    def test_missing_rmbg_and_dino_degrade_to_the_available_arms(self):
        summary, request = self.evaluate(rmbg_weights=str(self.root / "missing.onnx"), rmbg_sha256=None)
        self.assertEqual(summary["degraded"], 1)
        self.assertEqual(request["actual_arm"], "v1_direct")
        self.assertEqual(len(request["images"]), 2)
        self.assertNotIn("cosine similarity", request["prompt"])
        summary, request = self.evaluate(dino_weights=str(self.root / "missing"), dino_sha256=None)
        self.assertEqual(summary["degraded"], 1)
        self.assertEqual(request["actual_arm"], "v3_crop_only")
        self.assertEqual(len(request["images"]), 3)
        self.assertNotIn("cosine similarity", request["prompt"])
        self.assertNotIn("metric", request["tools"])

    def test_multiple_subjects_degrade_with_an_explanation(self):
        def two_subjects(image, threshold):
            scores = np.zeros((64, 64))
            scores[4:20, 4:20] = 1
            scores[44:60, 44:60] = 1
            return foreground(scores, image.size, threshold)

        self.rmbg.return_value.segment.side_effect = two_subjects
        summary, request = self.evaluate()
        self.assertEqual(summary["degraded"], 1)
        self.assertIn("disconnected", request["tools"]["degradation"]["reason"])
        self.assertEqual(request["actual_arm"], "v1_direct")

    def test_empty_mask_degrades_to_full_images(self):
        self.rmbg.return_value.segment.side_effect = lambda image, threshold: foreground(
            np.zeros((64, 64)), image.size, threshold,
        )
        summary, request = self.evaluate()
        self.assertEqual(summary["degraded"], 1)
        self.assertEqual(len(request["images"]), 2)
        self.assertNotIn("metric", request["tools"])
