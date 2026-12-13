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
            "degraded": "degradation" in tools,
            "cache_hit": bool(entry["cache_hit"]),
            "request_count": entry["request_count"],
            "sample": samples.get(entry["sample_id"]),
        }
    return snapshot, align_predictions(predictions, labels)

