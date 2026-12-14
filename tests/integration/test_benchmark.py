import hashlib
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch

from PIL import Image

from judgegate.tools.fg_segment import Foreground
from scripts import run_batch
from scripts.benchmark import run_experiments, summarize
from test_dev_jobs import MockModel


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.source = root / "source"
        self.workspace = root / "benchmark"
        data = self.source / run_experiments.DATA
        rows = []
        for name, color in (("affected", "red"), ("clamped", "blue")):
            images = {}
            for role, size in (("reference", 48), ("test", 64)):
                image = data / "media" / f"{name}-{role}.png"
                image.parent.mkdir(parents=True, exist_ok=True)
                pixels = Image.new("RGB", (size, size), color)
                if name == "affected":
                    pixels.paste("white", (11, 12, 21, 23))
                pixels.save(image)
                images[role] = {"path": image.relative_to(data).as_posix(),
                                "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}
            rows.append({"sample_id": name, "pair_id": name, "split": "dev", **images})
        self.index = data / "indexes/dev/inputs.jsonl"
        self.index.parent.mkdir(parents=True)
        self.index.write_text("".join(json.dumps(row) + "\n" for row in rows))
        (self.index.parent / "labels_external.jsonl").write_text("excluded by design")
        holdout = self.index.parent.parent / "frozen_test"
        holdout.mkdir()
        (holdout / "inputs.jsonl").write_text("excluded by design")
        weights = self.source / run_experiments.WEIGHTS
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"mock weights")
        self.protected = {
            self.source / "db/judgegate.sqlite": b"existing official database",
            self.source / "artifacts/masks/fixture": b"existing cache",
        }
        for path, content in self.protected.items():
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
        self.enterContext(patch.dict(os.environ, {"JUDGEGATE_WORKSPACE": str(self.source)}))

    def test_rejects_overlapping_and_existing_destinations(self):
        alias = self.workspace.with_name("source-alias")
        alias.symlink_to(self.source, target_is_directory=True)
        for workspace in (alias.resolve(), self.source / "child", self.source.parent, run_experiments.ROOT / "child"):
            with self.subTest(workspace=workspace), self.assertRaisesRegex(ValueError, "separate"):
                run_experiments.prepare_workspace(workspace, self.source)
        self.workspace.mkdir()
        with self.assertRaises(FileExistsError):
            run_experiments.prepare_workspace(self.workspace, self.source)
        for path, content in self.protected.items():
            self.assertEqual(path.read_bytes(), content)

    def test_rejects_frozen_sample_in_dev_index_before_creating_workspace(self):
        self.index.write_text(self.index.read_text().replace('"split": "dev"', '"split": "frozen_test"'))
        with self.assertRaisesRegex(ValueError, "only Dev"):
            run_experiments.prepare_workspace(self.workspace, self.source)
        self.assertFalse(self.workspace.exists())

    def test_four_groups_and_readonly_summary_with_mock_model(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), MockModel)
        server.requests = []
        server.unavailable_images = set()
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def run_in_process(command, *, stdout, stderr):
            # Keep the real batch CLI and HTTP transport while replacing only the model weights.
            with patch.object(sys, "argv", command[1:]), redirect_stdout(stdout), redirect_stderr(stdout):
                return CompletedProcess(command, run_batch.main())

        def segment(image, _threshold):
            mask = Image.new("L", image.size)
            if image.getpixel((0, 0)) == (0, 0, 255):
                mask.paste(255, (0, 0, *image.size))
            else:
                mask.paste(255, (8, 8, 36, 36))
            box = mask.getbbox()
            area = (box[2] - box[0]) * (box[3] - box[1]) / (image.width * image.height)
            return Foreground(mask, box, area)

        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        with patch("judgegate.pipeline.evidence.Rmbg") as rmbg, \
                patch.object(run_experiments.subprocess, "run", side_effect=run_in_process), redirect_stdout(io.StringIO()):
            rmbg.return_value.segment.side_effect = segment
            run_experiments.run_experiments(self.workspace, self.source, endpoint=endpoint,
                                            model="mock-model", deployment="mock-deployment")
            self.assertEqual(rmbg.return_value.segment.call_count, 4)
        data = self.workspace / run_experiments.DATA
        self.assertFalse((data / "indexes/frozen_test").exists())
        self.assertFalse((data / "indexes/dev/labels_external.jsonl").exists())
        for path, content in self.protected.items():
            self.assertEqual(path.read_bytes(), content)

        database = self.workspace / "db/judgegate.sqlite"
        before = database.read_bytes()
        groups = summarize.summarize(self.workspace)
        self.assertEqual([row["requests"] for row in groups], [2, 0, 2, 1])
        self.assertEqual([row["cache"]["rmbg"] for row in groups], [[0, 4], [4, 4], [4, 4], [4, 4]])
        self.assertEqual([row["cache"]["crop"] for row in groups], [[0, 2], [2, 2], [2, 2], [0, 2]])
        self.assertEqual([row["usage"]["total_tokens"] for row in groups], [20, 0, 20, 10])
        self.assertIsNone(groups[0]["usage"]["prompt_tokens"])
        self.assertEqual(groups[1]["model_request_seconds"], 0)
        self.assertIsNotNone(groups[1]["sample_p90_seconds"])
        self.assertEqual(groups[3]["unchanged_crop_payload_ids"], ["clamped"])
        self.assertEqual(database.read_bytes(), before)
        self.assertEqual(len(server.requests), 5)

        (self.workspace / "B.timings.jsonl").unlink()
        self.assertIsNone(summarize.summarize(self.workspace)[1]["sample_p90_seconds"])
