import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from judgegate.pipeline.runner import begin_run, execute_run
from judgegate.schemas import JudgeResult, Judgment, RequestAttempt
from judgegate.storage.repository import open_database


class BatchTests(unittest.TestCase):
    def test_resume_cache_and_image_error_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            inputs = workspace / "indexes" / "dev"
            inputs.mkdir(parents=True)
            samples = []
            for index, color in enumerate(("red", "green", "blue")):
                path = workspace / f"{index}.png"
                Image.new("RGB", (8, 4), color).save(path)
                image = {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                samples.append({
                    "sample_id": str(index), "pair_id": str(index), "split": "dev",
                    "reference": image, "test": image,
                })
            (workspace / "1.png").unlink()
            (inputs / "inputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in samples))

            def successful(sample_id, request, max_attempts):
                return JudgeResult(
                    sample_id=sample_id, status="PASS",
                    judgment=Judgment(identity_preserved=True, evidence="same color"),
                    attempts=[RequestAttempt(elapsed_seconds=0, status_code=200)],
                )

            def interrupt(sample_id, status):
                raise InterruptedError(sample_id)

            with open_database(workspace / "db" / "temporary.sqlite") as db, patch(
                "judgegate.pipeline.runner.VllmJudge.send", side_effect=successful,
            ) as send:
                settings = {
                    "data": workspace, "endpoint": "http://test.invalid/v1", "model": "model",
                    "deployment": "version-a", "prompt": "Compare images", "limit": 3,
                }
                run_id = begin_run(db, **settings)
                with self.assertRaises(InterruptedError):
                    execute_run(db, workspace, run_id, on_result=interrupt)
                self.assertEqual(send.call_count, 1)
                resumed = execute_run(db, workspace, run_id)
                self.assertEqual(resumed, {"completed": 3, "errors": 1, "cache_hits": 0, "requests": 2, "degraded": 0})

                (inputs / "labels_external.jsonl").write_text('{"sample_id":"0","binary_label":0}\n')
                repeated = execute_run(db, workspace, begin_run(db, **settings))
                self.assertEqual(repeated, {"completed": 3, "errors": 1, "cache_hits": 2, "requests": 0, "degraded": 0})

                changed = execute_run(db, workspace, begin_run(db, **{**settings, "prompt": "New rule"}))
                self.assertEqual(changed, {"completed": 3, "errors": 1, "cache_hits": 0, "requests": 2, "degraded": 0})
