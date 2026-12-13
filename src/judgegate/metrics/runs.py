"""Read saved Dev runs and enrich their predictions with external labels."""

import json
from pathlib import Path

from judgegate.datasets.loader import load_inputs
from judgegate.metrics.evaluation import align_predictions, load_external_labels
from judgegate.storage import repository


def run_rows(db, run_id: str, data_root: Path) -> tuple[dict, list[dict]]:
    snapshot = repository.run_snapshot(db, run_id)
    if snapshot.get("split") != "dev":
        raise ValueError("Week 2 scoring is limited to Dev runs")
    label_path = data_root / "indexes" / "dev" / "labels_external.jsonl"
    labels = load_external_labels(label_path)
    samples = load_inputs(data_root / "indexes" / "dev" / "inputs.jsonl")
    saved = db.execute(
        "SELECT sample_id, status, request, result, cache_hit, request_count FROM run_results WHERE run_id = ? ORDER BY sample_id",
        (run_id,),
    )
    predictions = {}
    for entry in saved:
        result = json.loads(entry["result"])
        request = json.loads(entry["request"]) if entry["request"] else {}
        judgment = result.get("judgment") or {}
        tools = request.get("tools") or {}
        predictions[entry["sample_id"]] = {
            "status": entry["status"],
            "prediction": int(judgment["identity_preserved"]) if "identity_preserved" in judgment else None,
            "evidence": judgment.get("evidence"),
            "actual_arm": request.get("actual_arm", snapshot.get("arm")),
            "request": request,
            "result": result,
            "degraded": "degradation" in tools,
            "cache_hit": bool(entry["cache_hit"]),
            "request_count": entry["request_count"],
            "sample": samples.get(entry["sample_id"]),
        }
    return snapshot, align_predictions(predictions, labels)


def complete_dev_runs(db, data_root: Path) -> list[dict]:
    """Return finished Dev runs whose saved result IDs match their snapshots."""
    expected_dev_ids = set(load_inputs(data_root / "indexes" / "dev" / "inputs.jsonl"))
    records = db.execute(
        "SELECT run_id, snapshot, finished_at FROM runs ORDER BY run_id DESC"
    ).fetchall()
    complete = []
    for record in records:
        snapshot = json.loads(record["snapshot"])
        if snapshot.get("split") != "dev" or not record["finished_at"]:
            continue
        expected_ids = snapshot.get("sample_ids") or []
        saved_ids = {
            row["sample_id"]
            for row in db.execute(
                "SELECT sample_id FROM run_results WHERE run_id = ?", (record["run_id"],)
            )
        }
        if set(expected_ids) != expected_dev_ids or saved_ids != expected_dev_ids:
            continue
        _, rows = run_rows(db, record["run_id"], data_root)
        complete.append({
            "run_id": record["run_id"],
            "snapshot": snapshot,
            "finished_at": record["finished_at"],
            "rows": rows,
        })
    return complete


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

    for row in rows:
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

        if row.get("request") is not None:
            judge_cache_lookups += 1
            judge_cache_hits += bool(row["cache_hit"])
        tools = ((row.get("request") or {}).get("tools") or {})
        for name in ("reference", "test", "crop", "metric"):
            item = tools.get(name)
            if isinstance(item, dict) and "cache_hit" in item:
                tool_cache_lookups += 1
                tool_cache_hits += bool(item["cache_hit"])

    attempts_total = sum((row.get("request_count") or 0) for row in rows)
    return {
        "requests": requests,
        "retries": retries,
        "tokens": token_total if token_attempts == attempts_total else None,
        "token_attempts": token_attempts,
        "attempts": attempts_total,
        "latency_total_seconds": sum(latencies) if latencies else None,
        "latency_mean_seconds": sum(latencies) / len(latencies) if latencies else None,
        "latency_attempts": len(latencies),
        "judge_cache_hits": judge_cache_hits,
        "judge_cache_lookups": judge_cache_lookups,
        "judge_cache_rate": judge_cache_hits / judge_cache_lookups if judge_cache_lookups else None,
        "tool_cache_hits": tool_cache_hits,
        "tool_cache_lookups": tool_cache_lookups,
        "tool_cache_rate": tool_cache_hits / tool_cache_lookups if tool_cache_lookups else None,
    }

