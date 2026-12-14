"""Read saved Dev runs and enrich their predictions with external labels."""

import hashlib
import json
from pathlib import Path

from judgegate.datasets.loader import load_inputs, split_index
from judgegate.metrics.evaluation import align_predictions, load_external_labels
from judgegate.storage import repository


def comparison_scope(old_snapshot, old_rows, new_snapshot, new_rows):
    """Compare a scoped web rerun on the requested samples shared with its baseline."""
    if old_snapshot["split"] != new_snapshot["split"]:
        raise ValueError("cannot compare runs from different splits")
    if old_snapshot["split"] == "frozen_test" and old_snapshot["index_sha256"] != new_snapshot["index_sha256"]:
        raise ValueError("Frozen Test runs must have the same input index digest")
    if not new_snapshot.get("web_job_key"):
        return old_rows, new_rows
    old_ids, new_ids = set(old_snapshot["sample_ids"]), set(new_snapshot["sample_ids"])
    if new_ids < old_ids:
        old_rows = [row for row in old_rows if row["sample_id"] in new_ids]
    return old_rows, new_rows


def run_rows(db, run_id: str, data_root: Path) -> tuple[dict, list[dict]]:
    snapshot = repository.run_snapshot(db, run_id)
    split = snapshot["split"]
    index = split_index(data_root, split)
    if split == "frozen_test":
        finished = db.execute("SELECT finished_at FROM runs WHERE run_id = ?", (run_id,)).fetchone()[0]
        if not finished or repository.saved_samples(db, run_id) != set(snapshot["sample_ids"]):
            raise ValueError("Frozen Test results are available only after the batch finishes")
        if hashlib.sha256(index.read_bytes()).hexdigest() != snapshot["index_sha256"]:
            raise ValueError("Frozen Test input index digest differs from the run snapshot")
    samples = load_inputs(index)
    if split == "frozen_test" and (
        snapshot["sample_ids"] != list(samples) or any(sample.split != split for sample in samples.values())
    ):
        raise ValueError("Frozen Test results must cover the full index")
    label_path = index.with_name("labels_external.jsonl")
    try:
        labels = load_external_labels(label_path)
    except FileNotFoundError:
        labels = None
    saved = db.execute(
        "SELECT sample_id, status, request, result, cache_hit, request_count FROM run_results WHERE run_id = ? ORDER BY sample_id",
        (run_id,),
    )
    predictions = {}
    for entry in saved:
        result = json.loads(entry["result"])
        request = json.loads(entry["request"]) if entry["request"] else None
        judgment = result.get("judgment") or {}
        tools = (request or {}).get("tools") or {}
        predictions[entry["sample_id"]] = {
            "status": entry["status"],
            "prediction": int(judgment["identity_preserved"]) if "identity_preserved" in judgment else None,
            "evidence": judgment.get("evidence"),
            "actual_arm": (request or {}).get("actual_arm", snapshot.get("arm")),
            "request": request,
            "result": result,
            "degraded": "degradation" in tools,
            "cache_hit": bool(entry["cache_hit"]),
            "request_count": entry["request_count"],
            "sample": samples.get(entry["sample_id"]),
        }
    return snapshot, align_predictions(predictions, labels)


def complete_runs(db, data_root: Path, *, split="dev", include_web_single=False) -> list[dict]:
    """List finished full batches and optionally finished single-sample Dev jobs."""
    index = split_index(data_root, split)
    records = db.execute(
        """SELECT run_id, snapshot, finished_at FROM runs
           WHERE finished_at IS NOT NULL AND json_extract(snapshot, '$.split') = ?
           ORDER BY run_id DESC""",
        (split,),
    ).fetchall()
    if not records:
        return []
    expected_ids = set(load_inputs(index))
    complete = []
    for record in records:
        snapshot = json.loads(record["snapshot"])
        saved_ids = repository.saved_samples(db, record["run_id"])
        expected = set(snapshot["sample_ids"])
        full = expected == expected_ids
        web_single = split == "dev" and include_web_single and snapshot.get("web_job_key") and len(expected) == 1
        if not expected or not expected <= expected_ids or saved_ids != expected or not (full or web_single):
            continue
        _, rows = run_rows(db, record["run_id"], data_root)
        complete.append({
            "run_id": record["run_id"],
            "snapshot": snapshot,
            "finished_at": record["finished_at"],
            "full": full,
            "rows": rows,
        })
    return complete


def complete_dev_runs(db, data_root: Path, *, include_web_single=False) -> list[dict]:
    return complete_runs(db, data_root, include_web_single=include_web_single)


def run_costs(rows: list[dict]) -> dict:
    """Summarize only work performed by this run, excluding reused VLM output."""
    requests = 0
    retries = 0
    token_total = 0
    token_attempts = 0
    latencies = []
    judge_cache_hits = 0
    judge_cache_lookups = 0
    tool_cache_hits = 0
    tool_cache_lookups = 0
    reused = 0

    for row in rows:
        request = row.get("request")
        if request and request.get("reused_from_run_id"):
            reused += 1
            continue
        request_count = row.get("request_count") or 0
        attempts = (row.get("result") or {}).get("attempts") or []
        requests += request_count
        retries += max(0, request_count - 1)
        for attempt in attempts[:request_count]:
            elapsed = attempt.get("elapsed_seconds")
            if isinstance(elapsed, (int, float)):
                latencies.append(float(elapsed))
            usage = attempt.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("total_tokens"), int):
                token_total += usage["total_tokens"]
                token_attempts += 1

        if request is not None:
            judge_cache_lookups += 1
            judge_cache_hits += bool(row["cache_hit"])
        tools = (request or {}).get("tools") or {}
        for name in ("reference", "test", "crop", "metric"):
            item = tools.get(name)
            if isinstance(item, dict) and "cache_hit" in item:
                tool_cache_lookups += 1
                tool_cache_hits += bool(item["cache_hit"])

    attempts_total = requests
    return {
        "requests": requests,
        "reused": reused,
        "retries": retries,
        "tokens": token_total if token_attempts == attempts_total else None,
        "token_attempts": token_attempts,
        "attempts": attempts_total,
        "latency_total_seconds": sum(latencies) if latencies and len(latencies) == attempts_total else None,
        "latency_mean_seconds": sum(latencies) / len(latencies) if latencies else None,
        "latency_attempts": len(latencies),
        "judge_cache_hits": judge_cache_hits,
        "judge_cache_lookups": judge_cache_lookups,
        "judge_cache_rate": judge_cache_hits / judge_cache_lookups if judge_cache_lookups else None,
        "tool_cache_hits": tool_cache_hits,
        "tool_cache_lookups": tool_cache_lookups,
        "tool_cache_rate": tool_cache_hits / tool_cache_lookups if tool_cache_lookups else None,
    }

