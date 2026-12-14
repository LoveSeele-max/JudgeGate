"""Run or resume a judgment batch on a recorded evaluation sample list."""

import fcntl
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx2

from judgegate.datasets.loader import load_inputs, split_index
from judgegate.experiments import DEV_ARMS, prompt_revision
from judgegate.llm.client import JudgeConfig, VllmJudge
from judgegate.pipeline.evidence import CropTools
from judgegate.schemas import ToolEvidence
from judgegate.storage import repository


def cache_key(endpoint, deployment, payload, *, split="dev"):
    key_data = {"endpoint": endpoint.rstrip("/"), "deployment": deployment, "payload": payload}
    if split == "frozen_test":
        key_data["split"] = split
    encoded = json.dumps(key_data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def require_split_unlock(split, unlock_frozen_test):
    if split == "frozen_test" and not unlock_frozen_test:
        raise ValueError("Frozen Test requires --unlock-frozen-test")
    if split == "dev" and unlock_frozen_test:
        raise ValueError("--unlock-frozen-test is only for Frozen Test runs")


def new_run_id(arm, started):
    return f"{started:%Y%m%dT%H%M%SZ}_{uuid4().hex[:12]}_{arm}"


def begin_run(db, *, data, endpoint, model, deployment, prompt, limit, arm="v1_direct", tools=None,
              prompt_version=None, split="dev", unlock_frozen_test=False):
    require_split_unlock(split, unlock_frozen_test)
    if split == "frozen_test" and limit is not None:
        raise ValueError("Frozen Test requires the full index")
    started = datetime.now(timezone.utc)
    run_id = new_run_id(arm, started)
    index = split_index(data, split)
    index_digest = hashlib.sha256(index.read_bytes()).hexdigest()
    samples = load_inputs(index)
    if not samples or any(sample.split != split for sample in samples.values()):
        raise ValueError(f"expected a nonempty {split} index")
    if limit is not None and limit > len(samples):
        raise ValueError(f"requested {limit} samples, but the Dev index has {len(samples)}")
    config = JudgeConfig(dataset_root=data, model=model, prompt=prompt)
    snapshot = {
        "arm": arm,
        "split": split,
        "started_at": started.isoformat(),
        "dataset_root": str(data),
        "index_sha256": index_digest,
        "sample_ids": list(samples)[:limit],
        "endpoint": endpoint,
        "deployment": deployment,
        "model": config.model,
        "prompt": config.prompt,
        "prompt_version": prompt_version or prompt_revision(config.prompt),
        "image_max_edge": config.image_max_edge,
        "max_attempts": config.max_attempts,
        "timeout_seconds": 90.0,
        "tools": tools,
    }
    repository.create_run(db, run_id, snapshot)
    return run_id


def execute_run(db, workspace, run_id, *, api_key=None, on_result=None, on_timing=None, unlock_frozen_test=False):
    snapshot = repository.run_snapshot(db, run_id)
    if snapshot.get("arm") not in DEV_ARMS:
        raise ValueError("unsupported judgment arm")
    require_split_unlock(snapshot.get("split"), unlock_frozen_test)
    directory = workspace / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"run is already active: {run_id}") from error
        return _execute(db, workspace, run_id, snapshot, api_key, on_result, on_timing)


def _execute(db, workspace, run_id, snapshot, api_key, on_result, on_timing):
    data = Path(snapshot["dataset_root"])
    split = snapshot["split"]
    index = split_index(data, split)
    if hashlib.sha256(index.read_bytes()).hexdigest() != snapshot["index_sha256"]:
        raise ValueError(f"{split} index changed since the start of this run")
    samples = load_inputs(index)
    if not snapshot["sample_ids"] or any(
        sample_id not in samples or samples[sample_id].split != split for sample_id in snapshot["sample_ids"]
    ):
        raise ValueError(f"run contains a sample outside the {split} index")
    if split == "frozen_test" and snapshot["sample_ids"] != list(samples):
        raise ValueError("Frozen Test requires the full index in recorded order")
    completed = repository.saved_samples(db, run_id)
    config = JudgeConfig(
        dataset_root=data, model=snapshot["model"], prompt=snapshot["prompt"],
        image_max_edge=snapshot["image_max_edge"], max_attempts=snapshot["max_attempts"],
        artifact_root=workspace / "artifacts",
    )
    tools = CropTools(workspace, snapshot) if snapshot["arm"] != "v1_direct" else None
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx2.Client(
        base_url=snapshot["endpoint"].rstrip("/") + "/", timeout=snapshot["timeout_seconds"],
        headers=headers, trust_env=False,
    ) as http:
        judge = VllmJudge(http)
        for sample_id in snapshot["sample_ids"]:
            if sample_id in completed:
                continue
            if on_timing is None:
                status = _evaluate(db, run_id, samples[sample_id], judge, config, snapshot, tools)
            else:
                started = perf_counter()
                try:
                    status = _evaluate(db, run_id, samples[sample_id], judge, config, snapshot, tools)
                finally:
                    on_timing(run_id, sample_id, perf_counter() - started)
            if on_result is not None:
                on_result(sample_id, status)
    return repository.complete_run(db, run_id, datetime.now(timezone.utc).isoformat())


def _evaluate(db, run_id, sample, judge, config, snapshot, tools):
    trace = {}
    evidence = ToolEvidence()
    if tools is not None:
        try:
            evidence = tools.build(sample, trace)
        except (ImportError, OSError, ValueError) as error:
            trace["degradation"] = {"actual_arm": "v1_direct", "reason": str(error)}
    try:
        request = judge.prepare(sample, evidence, config)
    except (OSError, ValueError) as error:
        repository.save_result(
            db, run_id, sample.sample_id, "ERROR", None,
            {"sample_id": sample.sample_id, "status": "ERROR", "error_kind": "image", "error": str(error)},
            key=None, hit=False, request_count=0,
        )
        return "ERROR"
    key = cache_key(snapshot["endpoint"], snapshot["deployment"], request.payload, split=snapshot["split"])
    cached = repository.cached_result(db, key)
    if cached is None:
        result = judge.send(sample.sample_id, request, config.max_attempts).model_dump(mode="json")
        calls = len(result["attempts"])
    else:
        result = {**cached, "sample_id": sample.sample_id}
        calls = 0
    request_summary = request.summary if tools is None else {
        **request.summary,
        "actual_arm": trace.get("degradation", {}).get("actual_arm", snapshot["arm"]),
        "tools": trace,
    }
    repository.save_result(
        db, run_id, sample.sample_id, result["status"], request_summary, result,
        key=key, hit=cached is not None, request_count=calls,
    )
    return result["status"]
