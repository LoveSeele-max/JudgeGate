"""Load the sanitized, read-only historical replay export."""

import json
from pathlib import Path


def load_export(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("schema_version") != 1 or payload.get("mode") != "historical_replay_demo":
        raise ValueError("unsupported demo export")
    runs = payload.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("demo export has no runs")
    result = []
    for run in runs:
        if not isinstance(run.get("run_id"), str) or run.get("split") not in ("dev", "frozen_test"):
            raise ValueError("demo run has invalid identity")
        rows = run.get("rows")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"demo run {run.get('run_id')} has no rows")
        if len({row.get("sample_id") for row in rows}) != len(rows):
            raise ValueError(f"demo run {run['run_id']} has duplicate sample IDs")
        for row in rows:
            if row.get("status") not in ("PASS", "FAIL", "ERROR"):
                raise ValueError(f"demo run {run['run_id']} has invalid status")
            if row.get("request") and any(key in json.dumps(row["request"]) for key in ("/home/", "127.0.0.1", "api_key")):
                raise ValueError("demo export contains a private path or service address")
        result.append({
            "run_id": run["run_id"],
            "snapshot": {**run.get("snapshot", {}), "split": run["split"]},
            "finished_at": run.get("finished_at"),
            "full": True,
            "rows": rows,
        })
    return result
