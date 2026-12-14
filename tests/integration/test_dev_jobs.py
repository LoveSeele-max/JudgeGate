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
from judgegate.metrics.runs import complete_runs, run_costs, run_rows
from judgegate.pipeline.dev_jobs import dev_data, retry_failed_job, submit_rerun, web_jobs, worker_active
from judgegate.pipeline.runner import begin_run, execute_run
from judgegate.storage import repository


class MockModel(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(payload)
        reference = payload["messages"][0]["content"][2]["image_url"]["url"]
        if reference in self.server.unavailable_images:
            self.send_error(503)
            return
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
        self._saved_demo_environment = {
            name: os.environ.get(name) for name in ("JUDGEGATE_DEMO", "JUDGEGATE_DEMO_EXPORT")
        }
        for name in self._saved_demo_environment:
            os.environ.pop(name, None)
        self.addCleanup(self._restore_demo_environment)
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
        self.endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        server.requests = []
        server.unavailable_images = set()
        self.unavailable_images = server.unavailable_images
        self.requests = server.requests
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.wait_for_workers)
        with repository.open_database(self.database) as db:
            self.baseline = begin_run(
                db, data=self.data, endpoint=self.endpoint,
                model="mock-model", deployment="mock-deployment", prompt="Compare subjects", limit=None,
            )
            self.assertEqual(execute_run(db, self.workspace, self.baseline)["requests"], 2)

    def _restore_demo_environment(self):
        for name, value in self._saved_demo_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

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

    def saved_job(self, run_id):
        with repository.open_database(self.database, readonly=True) as db:
            run = db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            results = db.execute(
                "SELECT * FROM run_results WHERE run_id = ? ORDER BY sample_id", (run_id,),
            ).fetchall()
            return dict(run), [dict(row) for row in results]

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

    def test_app_retries_503_after_service_recovers_and_keeps_failure_evidence(self):
        app_path = Path(__file__).resolve().parents[2] / "apps/workbench.py"
        reference = self.requests[1]["messages"][0]["content"][2]["image_url"]["url"]
        self.unavailable_images.add(reference)
        prompt = "Mock 503 and recovery"
        with patch.dict(os.environ, {"JUDGEGATE_WORKSPACE": str(self.workspace)}):
            app = AppTest.from_file(str(app_path)).run()
            app.radio[0].set_value("单条 Dev").run()
            next(item for item in app.selectbox if item.label == "指定 Dev 样本").set_value("b")
            app.text_area[0].set_value(prompt)
            next(item for item in app.button if item.label == "提交 Dev 重跑").click().run()
            failed_id = app.selectbox(key="selected_job").value
            failed = self.wait_for_job(failed_id)
            self.assertEqual((failed["errors"], failed["requests"]), (1, 3))
            original = self.saved_job(failed_id)
            self.assertEqual([attempt["status_code"] for attempt in json.loads(original[1][0]["result"])["attempts"]], [503] * 3)

            self.unavailable_images.clear()
            self.assertEqual(submit_rerun(self.workspace, self.baseline, prompt, "b"), failed_id)
            self.assertEqual(len(self.requests), 5)
            app.run()
            next(item for item in app.button if item.label == "重试失败样本").click().run()
            self.assertFalse(app.exception)
            retry_id = app.selectbox(key="selected_job").value
            self.assertNotEqual(retry_id, failed_id)
            retried = self.wait_for_job(retry_id)
            self.assertEqual((retried["completed"], retried["errors"], retried["requests"]), (1, 0, 1))
            self.assertEqual(json.loads(retried["snapshot"])["retry_of_run_id"], failed_id)
            self.assertEqual(self.requests[-1], self.requests[-2])
            app.run()
            captions = [item.value for item in app.caption]
            self.assertIn(f"重试来源 · {failed_id}", captions)
            self.assertTrue(any("判决成功 1/1 · ERROR 0 · 实际请求 1" in caption for caption in captions))
            next(item for item in app.button if item.label == "打开新旧结果对比").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key="old_run").value, failed_id)
            self.assertEqual(app.selectbox(key="new_run").value, retry_id)
            self.assertTrue(any("503" in warning.value for warning in app.warning))
            self.assertTrue(any(item.value == "mock model evidence" for item in app.markdown))

        self.assertEqual(self.saved_job(failed_id), original)
        self.assertEqual(submit_rerun(self.workspace, self.baseline, prompt, "b"), retry_id)
        with self.assertRaisesRegex(ValueError, "无需重试"):
            retry_failed_job(self.workspace, retry_id)
        self.assertEqual(len(self.requests), 6)

    def test_partial_failure_and_concurrent_retry_send_only_failed_sample(self):
        reference = self.requests[1]["messages"][0]["content"][2]["image_url"]["url"]
        self.unavailable_images.add(reference)
        prompt = "Mock partial failure"
        failed_id = submit_rerun(self.workspace, self.baseline, prompt)
        failed = self.wait_for_job(failed_id)
        self.assertEqual((failed["completed"], failed["errors"], failed["requests"]), (2, 1, 4))
        original = self.saved_job(failed_id)

        self.unavailable_images.clear()
        first_retry_request = len(self.requests)
        with ThreadPoolExecutor(4) as pool:
            retry_ids = list(pool.map(lambda _: retry_failed_job(self.workspace, failed_id), range(4)))
        self.assertEqual(len(set(retry_ids)), 1)
        retry_id = retry_ids[0]
        retried = self.wait_for_job(retry_id)
        self.assertEqual((retried["completed"], retried["errors"], retried["requests"], retried["reused"]), (2, 0, 1, 1))
        self.assertEqual(self.requests[first_retry_request:], [self.requests[first_retry_request - 1]])
        with repository.open_database(self.database, readonly=True) as db:
            _, rows = run_rows(db, retry_id, self.data)
            self.assertEqual(len(web_jobs(db)), 2)
        saved_success = rows[0]
        self.assertEqual(saved_success["request"]["reused_from_run_id"], failed_id)
        self.assertEqual(saved_success["result"], json.loads(original[1][0]["result"]))
        costs = run_costs(rows)
        self.assertEqual((costs["requests"], costs["tokens"], costs["judge_cache_lookups"]), (1, 10, 1))
        self.assertEqual(self.saved_job(failed_id), original)

    def test_interrupted_web_job_resumes_same_run_and_skips_saved_sample(self):
        prompt = "Mock interruption"
        with patch("judgegate.pipeline.dev_jobs.start_worker"):
            run_id = submit_rerun(self.workspace, self.baseline, prompt)

        def interrupt(*_):
            raise InterruptedError

        with repository.open_database(self.database) as db, self.assertRaises(InterruptedError):
            execute_run(db, self.workspace, run_id, on_result=interrupt)
        self.assertEqual(len(self.requests), 3)
        with self.assertRaisesRegex(ValueError, "尚未结束"):
            retry_failed_job(self.workspace, run_id)
        self.assertEqual(submit_rerun(self.workspace, self.baseline, prompt), run_id)
        resumed = self.wait_for_job(run_id)
        self.assertEqual((resumed["completed"], resumed["requests"]), (2, 2))
        self.assertEqual(len(self.requests), 4)

    def test_rejects_frozen_baseline_and_unknown_sample(self):
        with repository.open_database(self.database) as db:
            snapshot = repository.run_snapshot(db, self.baseline)
            repository.create_run(db, "frozen-fixture", {
                **snapshot, "split": "frozen_test", "web_job_key": "frozen-fixture",
            })
            with self.assertRaisesRegex(ValueError, "requires --unlock-frozen-test"):
                execute_run(db, self.workspace, "frozen-fixture")
        with self.assertRaisesRegex(ValueError, "Dev"):
            submit_rerun(self.workspace, "frozen-fixture", "Compare subjects")
        with self.assertRaisesRegex(ValueError, "Dev"):
            retry_failed_job(self.workspace, "frozen-fixture")
        with self.assertRaisesRegex(ValueError, "Dev"):
            submit_rerun(self.workspace, self.baseline, "Compare subjects", "frozen-only")
        self.assertEqual(len(self.requests), 2)

    def test_frozen_cli_unlock_resume_comparison_and_readonly_workbench(self):
        root = Path(__file__).resolve().parents[2]
        holdout = self.index.with_name("frozen_test")
        holdout.mkdir()
        sample = json.loads((self.index / "inputs.jsonl").read_text().splitlines()[0])
        sample.update(sample_id="mock-held-out", pair_id="mock-held-out", split="frozen_test")
        # Identical bytes in this synthetic case exercise cache isolation across splits.
        (holdout / "inputs.jsonl").write_text(json.dumps(sample) + "\n")
        self.labels.write_text('{"sample_id":"a","binary_label":1}\n{"sample_id":"b","binary_label":1}\n')

        def cli(script, *args):
            return subprocess.run(
                [sys.executable, str(root / "scripts" / script), "--workspace", str(self.workspace), *args],
                capture_output=True, text=True, timeout=20,
            )

        options = ("--split", "frozen_test", "--base-url", self.endpoint, "--model", "mock-model",
                   "--deployment", "mock-deployment")
        prompt_file = self.workspace / "fixture-prompt.txt"
        prompt_file.write_text("Compare subjects")
        options += ("--prompt-file", str(prompt_file))
        denied = cli("run_batch.py", *options)
        self.assertEqual(denied.returncode, 2)
        self.assertIn("--unlock-frozen-test", denied.stderr)
        limited = cli("run_batch.py", *options, "--unlock-frozen-test", "--limit", "1")
        self.assertEqual(limited.returncode, 2)
        self.assertEqual(len(self.requests), 2)
        with repository.open_database(self.database, readonly=True) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 1)

        def run_frozen():
            result = cli("run_batch.py", *options, "--unlock-frozen-test")
            self.assertEqual(result.returncode, 0, result.stderr)
            lines = result.stdout.splitlines()
            return json.loads(lines[0])["run_id"], json.loads(lines[-1])

        first, original = run_frozen()  # No label file exists during mock inference.
        second, cached = run_frozen()
        self.assertNotEqual(first, second)
        self.assertEqual((original["requests"], cached["requests"], cached["cache_hits"]), (1, 0, 1))
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(self.requests[0], self.requests[-1])
        self.assertEqual(cli("run_batch.py", "--resume", first).returncode, 2)
        self.assertEqual(cli("run_batch.py", "--resume", first, "--unlock-frozen-test").returncode, 0)
        self.assertEqual(len(self.requests), 3)

        crossed = cli("compare_runs.py", "--old", self.baseline, "--new", first)
        self.assertEqual(crossed.returncode, 2)
        self.assertIn("different splits", crossed.stderr)
        (holdout / "labels_external.jsonl").write_text('{"sample_id":"mock-held-out","binary_label":0}\n')
        compared = cli("compare_runs.py", "--old", first, "--new", second)
        self.assertEqual(compared.returncode, 0, compared.stderr)
        self.assertIn("# Frozen Test 回归报告", compared.stdout)
        self.assertIn("| Accuracy | 0.000 | 0.000 |", compared.stdout)
        with repository.open_database(self.database) as db:
            snapshot = repository.run_snapshot(db, first)
            repository.create_run(db, "unfinished-holdout", snapshot)
            with self.assertRaisesRegex(ValueError, "after the batch finishes"):
                run_rows(db, "unfinished-holdout", self.data)
            self.assertEqual({run["run_id"] for run in complete_runs(db, self.data, split="frozen_test")}, {first, second})

        before = self.database.read_bytes()
        with patch.dict(os.environ, {"JUDGEGATE_WORKSPACE": str(self.workspace)}):
            app = AppTest.from_file(str(root / "apps/workbench.py")).run()
            next(item for item in app.selectbox if item.label == "数据划分").set_value("Frozen Test").run()
            self.assertFalse(app.exception)
            self.assertNotIn("实验运行", [tab.label for tab in app.tabs])
            self.assertFalse(app.button)
            self.assertEqual(set(app.dataframe[0].value["Run ID"]), {first, second})
            self.assertEqual(app.dataframe[0].value.iloc[0]["Accuracy"], "0.0%")
            next(item for item in app.selectbox if item.label == "数据划分").set_value("Dev").run()
            self.assertIn("实验运行", [tab.label for tab in app.tabs])
        self.assertEqual(self.database.read_bytes(), before)
        self.assertEqual(len(self.requests), 3)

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
