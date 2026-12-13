"""Submit and monitor detached Dev reruns from the workbench."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from threading import Thread

from judgegate.datasets.loader import load_inputs
from judgegate.experiments import DEV_ARMS, prompt_revision, prompt_version
from judgegate.pipeline.runner import execute_run, new_run_id
from judgegate.storage import repository


def dev_data(workspace):
    return workspace / "datasets" / "subjects2k" / "week1"


def web_jobs(db):
    return db.execute("""
        SELECT runs.run_id, snapshot, finished_at, COUNT(run_results.sample_id) AS completed,
               COALESCE(SUM(run_results.status = 'ERROR'), 0) AS errors,
               COALESCE(SUM(json_type(request, '$.reused_from_run_id') IS NOT NULL), 0) AS reused,
               COALESCE(SUM(cache_hit), 0) AS cache_hits,
               COALESCE(SUM(request_count), 0) AS requests
        FROM runs LEFT JOIN run_results USING (run_id)
        WHERE json_extract(snapshot, '$.split') = 'dev'
          AND json_type(snapshot, '$.web_job_key') = 'text'
        GROUP BY runs.run_id ORDER BY runs.run_id DESC
    """).fetchall()


def matching_dev_samples(workspace, snapshot):
    if snapshot.get("split") != "dev" or snapshot.get("arm") not in DEV_ARMS:
        raise ValueError("只能基于受支持的 Dev 运行提交")
    data = dev_data(workspace).resolve()
    index = data / "indexes" / "dev" / "inputs.jsonl"
    if Path(snapshot["dataset_root"]).resolve() != data:
        raise ValueError("当前 Dev 输入与运行快照不一致")
    if snapshot["index_sha256"] != hashlib.sha256(index.read_bytes()).hexdigest():
        raise ValueError("当前 Dev 输入与运行快照不一致")
    samples = load_inputs(index)
    if not samples or any(sample.split != "dev" for sample in samples.values()):
        raise ValueError("需要非空且只包含 Dev 图对的索引")
    return samples


def submit_rerun(workspace, baseline_id, prompt, sample_id=None):
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Prompt 不能为空")
    with repository.open_database(workspace / "db" / "judgegate.sqlite") as db:
        baseline = repository.run_snapshot(db, baseline_id)
        samples = matching_dev_samples(workspace, baseline)
        saved = repository.saved_samples(db, baseline_id)
        if set(baseline["sample_ids"]) != samples.keys() or saved != samples.keys():
            raise ValueError("请选择已完成的全量 Dev 基线")
        if db.execute("SELECT finished_at FROM runs WHERE run_id = ?", (baseline_id,)).fetchone()[0] is None:
            raise ValueError("基线运行尚未结束")
        if sample_id is not None and sample_id not in samples:
            raise ValueError("样本不在 Dev 索引中")
        selected = list(samples) if sample_id is None else [sample_id]
        job_key = hashlib.sha256(json.dumps([baseline_id, prompt, selected]).encode()).hexdigest()

        # Serialize the lookup and insert across browser sessions without changing the existing schema.
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute(
            """SELECT run_id FROM runs AS task
               WHERE json_extract(task.snapshot, '$.web_job_key') = ?
                 AND NOT EXISTS (
                     SELECT 1 FROM runs AS retry
                     WHERE json_extract(retry.snapshot, '$.retry_of_run_id') = task.run_id
                 )""",
            (job_key,),
        ).fetchone()
        if existing:
            db.commit()
            run_id = existing["run_id"]
        else:
            started = datetime.now(timezone.utc)
            run_id = new_run_id(baseline["arm"], started)
            baseline.pop("retry_of_run_id", None)
            repository.create_run(db, run_id, {
                **baseline,
                "started_at": started.isoformat(),
                "sample_ids": selected,
                "prompt": prompt,
                "prompt_version": (
                    prompt_version(baseline_id, baseline) if prompt == baseline["prompt"] else prompt_revision(prompt)
                ),
                "baseline_run_id": baseline_id,
                "web_job_key": job_key,
            })
    start_worker(workspace, run_id)
    return run_id


def retry_failed_job(workspace, failed_run_id):
    """Create at most one retry for a completed failed attempt."""
    with repository.open_database(workspace / "db" / "judgegate.sqlite") as db, db:
        db.execute("BEGIN IMMEDIATE")
        source = db.execute(
            "SELECT snapshot, finished_at FROM runs WHERE run_id = ?", (failed_run_id,),
        ).fetchone()
        if source is None:
            raise ValueError("运行不存在")
        snapshot = json.loads(source["snapshot"])
        if snapshot.get("split") != "dev" or not snapshot.get("web_job_key"):
            raise ValueError("只能重试网页 Dev 任务")
        if not source["finished_at"]:
            raise ValueError("任务尚未结束，请继续原任务")
        existing = db.execute(
            "SELECT run_id FROM runs WHERE json_extract(snapshot, '$.retry_of_run_id') = ?",
            (failed_run_id,),
        ).fetchone()
        if existing:
            run_id = existing["run_id"]
        else:
            results = db.execute("SELECT sample_id, status FROM run_results WHERE run_id = ?", (failed_run_id,)).fetchall()
            if not any(row["status"] == "ERROR" for row in results):
                raise ValueError("已成功的任务无需重试")
            samples = matching_dev_samples(workspace, snapshot)
            expected = set(snapshot["sample_ids"])
            if not expected <= samples.keys() or expected != {row["sample_id"] for row in results}:
                raise ValueError("原任务结果与 Dev 运行快照不一致")
            started = datetime.now(timezone.utc)
            run_id = new_run_id(snapshot["arm"], started)
            repository.create_run(db, run_id, {
                **snapshot, "started_at": started.isoformat(), "retry_of_run_id": failed_run_id,
            }, reuse_successes_from=failed_run_id)
    start_worker(workspace, run_id)
    return run_id


def start_worker(workspace, run_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("无效的运行 ID")
    with repository.open_database(workspace / "db" / "judgegate.sqlite", readonly=True) as db:
        row = db.execute("SELECT snapshot, finished_at FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise ValueError("运行不存在")
    snapshot = json.loads(row["snapshot"])
    if snapshot.get("split") != "dev" or not snapshot.get("web_job_key"):
        raise ValueError("只能启动网页 Dev 任务")
    if row["finished_at"]:
        return
    directory = workspace / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        with repository.open_database(workspace / "db" / "judgegate.sqlite", readonly=True) as db:
            if db.execute("SELECT finished_at FROM runs WHERE run_id = ?", (run_id,)).fetchone()[0]:
                return
        with (directory / "worker.log").open("ab") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "judgegate.pipeline.dev_jobs", str(workspace), run_id],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                start_new_session=True, pass_fds=(lock.fileno(),),
            )
        Thread(target=process.wait, daemon=True).start()


def worker_active(workspace, run_id):
    lock_path = workspace / "runs" / run_id / ".worker.lock"
    try:
        with lock_path.open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("run_id")
    args = parser.parse_args()
    with repository.open_database(args.workspace / "db" / "judgegate.sqlite") as db:
        snapshot = repository.run_snapshot(db, args.run_id)
        if snapshot.get("split") != "dev" or not snapshot.get("web_job_key"):
            parser.error("expected a web Dev job")
        if Path(snapshot["dataset_root"]).resolve() != dev_data(args.workspace).resolve():
            parser.error("expected the workspace Dev dataset")
        summary = execute_run(db, args.workspace, args.run_id, api_key=os.environ.get("JUDGEGATE_API_KEY"))
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
