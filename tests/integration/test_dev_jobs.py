import hashlib
import json
import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from judgegate.metrics.evaluation import binary_metrics
from judgegate.metrics.runs import run_rows
from judgegate.pipeline.dev_jobs import dev_data, submit_rerun, web_jobs, worker_active
from judgegate.pipeline.runner import begin_run, execute_run
from judgegate.storage import repository


class MockModel(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(payload)
        body = json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                "identity_preserved": True, "evidence": "mock model evidence",
            })}}],
            "usage": {"total_tokens": 10},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


class DevJobTests(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(self.enterContext(TemporaryDirectory()))
        self.data = dev_data(self.workspace)
        self.index = self.data / "indexes" / "dev"
        self.index.mkdir(parents=True)
        samples = []
        for sample_id, color in (("a", "red"), ("b", "blue")):
            path = self.data / f"{sample_id}.png"
            Image.new("RGB", (16, 16), color).save(path)
            image = {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            samples.append({
                "sample_id": sample_id, "pair_id": sample_id, "split": "dev",
                "reference": image, "test": image,
            })
        (self.index / "inputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in samples))
        self.labels = self.index / "labels_external.jsonl"
        self.database = self.workspace / "db" / "judgegate.sqlite"
        server = ThreadingHTTPServer(("127.0.0.1", 0), MockModel)
        server.requests = []
        self.requests = server.requests
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.wait_for_workers)
        with repository.open_database(self.database) as db:
            self.baseline = begin_run(
                db, data=self.data, endpoint=f"http://127.0.0.1:{server.server_port}/v1",
                model="mock-model", deployment="mock-deployment", prompt="Compare subjects", limit=None,
            )
            self.assertEqual(execute_run(db, self.workspace, self.baseline)["requests"], 2)

    def wait_for_workers(self):
        deadline = monotonic() + 10
        while monotonic() < deadline:
            if not any(worker_active(self.workspace, path.name) for path in (self.workspace / "runs").iterdir()):
                return
            sleep(0.05)
        self.fail("background worker did not exit")

    def wait_for_job(self, run_id):
        deadline = monotonic() + 10
        while monotonic() < deadline:
            with repository.open_database(self.database, readonly=True) as db:
                job = next(job for job in web_jobs(db) if job["run_id"] == run_id)
            if job["finished_at"]:
                return job
            sleep(0.05)
        self.fail((self.workspace / "runs" / run_id / "worker.log").read_text())

    def test_concurrent_duplicate_single_and_full_reruns(self):
        with ThreadPoolExecutor(2) as pool:
            ids = list(pool.map(
                lambda _: submit_rerun(self.workspace, self.baseline, "Compare distinctive details", "b"), range(2),
            ))
        self.assertEqual(ids[0], ids[1])
        single = self.wait_for_job(ids[0])
        self.assertEqual((single["completed"], single["requests"]), (1, 1))
        self.assertEqual(submit_rerun(self.workspace, self.baseline, "Compare distinctive details", "b"), ids[0])
        full = self.wait_for_job(submit_rerun(self.workspace, self.baseline, "Compare subjects"))
        self.assertEqual((full["completed"], full["requests"], full["cache_hits"]), (2, 0, 2))
        with repository.open_database(self.database, readonly=True) as db:
            snapshot = repository.run_snapshot(db, ids[0])
            self.assertEqual(snapshot["sample_ids"], ["b"])
            self.assertTrue(snapshot["prompt_version"].startswith("sha256:"))
            self.assertEqual(repository.run_snapshot(db, self.baseline)["prompt"], "Compare subjects")
        self.assertEqual(len(self.requests), 3)

    def test_rejects_frozen_baseline_and_unknown_sample(self):
        with repository.open_database(self.database) as db:
            snapshot = repository.run_snapshot(db, self.baseline)
            repository.create_run(db, "frozen-fixture", {**snapshot, "split": "frozen_test"})
            with self.assertRaisesRegex(ValueError, "only supported Dev"):
                execute_run(db, self.workspace, "frozen-fixture")
        with self.assertRaisesRegex(ValueError, "Dev"):
            submit_rerun(self.workspace, "frozen-fixture", "Compare subjects")
        with self.assertRaisesRegex(ValueError, "Dev"):
            submit_rerun(self.workspace, self.baseline, "Compare subjects", "frozen-only")
        self.assertEqual(len(self.requests), 2)

    def test_missing_labels_preserve_replay_and_restore_scoring(self):
        root = Path(__file__).resolve().parents[2]
        with patch.dict(os.environ, {"JUDGEGATE_WORKSPACE": str(self.workspace)}):
            app = AppTest.from_file(str(root / "apps/workbench.py")).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("labels_external.jsonl" in item.value for item in app.warning))
            self.assertTrue(any(item.value == "mock model evidence" for item in app.markdown))
            cli = subprocess.run(
                [sys.executable, str(root / "scripts/compare_runs.py"), "--old", self.baseline, "--new", self.baseline],
                check=True, capture_output=True, text=True,
            )
            self.assertIn("未计分", cli.stdout)
            self.assertIn("缺少公开标签文件", cli.stdout)
            self.labels.write_text('{"sample_id":"b","binary_label":0}\n{"sample_id":"a","binary_label":1}\n')
            app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.warning)
            self.assertEqual(app.dataframe[0].value.iloc[0]["Accuracy"], "50.0%")
        with repository.open_database(self.database, readonly=True) as db:
            _, rows = run_rows(db, self.baseline, self.data)
        self.assertEqual(binary_metrics(rows)["scored"], 2)
        self.assertEqual(len(self.requests), 2)

    def test_app_submits_selects_and_opens_single_rerun(self):
        app_path = Path(__file__).resolve().parents[2] / "apps/workbench.py"
        with patch.dict(os.environ, {"JUDGEGATE_WORKSPACE": str(self.workspace)}):
            app = AppTest.from_file(str(app_path)).run()
            app.radio[0].set_value("单条 Dev").run()
            next(item for item in app.selectbox if item.label == "指定 Dev 样本").set_value("b")
            next(item for item in app.button if item.label == "提交 Dev 重跑").click().run()
            self.assertFalse(app.exception)
            run_id = next(item for item in app.selectbox if item.label == "网页任务").value
            self.assertEqual(self.wait_for_job(run_id)["cache_hits"], 1)
            app.run()
            next(item for item in app.button if item.label == "打开新旧结果对比").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key="new_run").value, run_id)
            self.assertEqual(next(item for item in app.selectbox if item.label == "Dev 图对").options, ["b"])
        self.assertEqual(len(self.requests), 2)

    def test_app_lists_complete_runs_from_another_model(self):
        with repository.open_database(self.database) as db:
            baseline = repository.run_snapshot(db, self.baseline)
            extra = begin_run(
                db, data=self.data, endpoint=baseline["endpoint"], model="another-model",
                deployment="another-deployment", prompt=baseline["prompt"], limit=None,
                prompt_version="another-prompt-v1",
            )
            execute_run(db, self.workspace, extra)
        app_path = Path(__file__).resolve().parents[2] / "apps/workbench.py"
        with patch.dict(os.environ, {"JUDGEGATE_WORKSPACE": str(self.workspace)}):
            app = AppTest.from_file(str(app_path)).run()
        self.assertFalse(app.exception)
        versions = app.dataframe[0].value.set_index("Run ID")["版本"]
        self.assertEqual(set(versions.index), {self.baseline, extra})
        self.assertIn("another-model · another-prompt-v1", versions[extra])
        self.assertEqual(len(self.requests), 4)
