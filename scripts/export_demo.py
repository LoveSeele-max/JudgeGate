"""Export real historical results as a path-free, image-free replay bundle."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from judgegate.metrics.runs import run_rows
from judgegate.storage.repository import open_database, run_snapshot


DEFAULT_RUNS = [
    "20261213T075107Z_e38b51f8b14d_v1_direct",
    "20261213T075150Z_8a8b655e47ce_v3_crop_only",
    "20261213T075323Z_3a15fd0d1a88_v4_crop_metric",
    "20261213T094431Z_27cfd6b2a4af_v3_crop_only",
    "20261214T091204Z_d05940590595_v1_direct",
    "20261214T091230Z_1749a73a792f_v3_crop_only",
    "20261214T091324Z_edebc00c73a0_v4_crop_metric",
]


def sanitize_request(request):
    if request is None:
        return None
    tools = {}
    for name, detail in (request.get("tools") or {}).items():
        if isinstance(detail, dict):
            tools[name] = {key: value for key, value in detail.items() if key not in {"path", "rmbg_weights", "dino_weights"}}
        elif name != "degradation":
            tools[name] = detail
    return {
        "model": request.get("model"),
        "prompt_sha256": hashlib.sha256((request.get("prompt") or "").encode()).hexdigest(),
        "images": [
            {key: item[key] for key in ("role", "source_sha256", "sent_sha256", "bytes") if key in item}
            for item in request.get("images", [])
        ],
        "parameters": request.get("parameters"),
        "actual_arm": request.get("actual_arm"),
        "tools": tools,
    }


def sanitize_result(result):
    attempts = []
    for attempt in result.get("attempts") or []:
        attempts.append({
            key: attempt.get(key)
            for key in ("status_code", "elapsed_seconds", "usage", "error_kind", "error", "finish_reason")
            if attempt.get(key) is not None
        })
    return {"sample_id": result.get("sample_id"), "status": result.get("status"),
            "judgment": result.get("judgment"), "attempts": attempts}


def export(workspace: Path, output: Path, run_ids):
    data_root = workspace / "datasets/subjects2k/week1"
    exported = []
    with open_database(workspace / "db/judgegate.sqlite", readonly=True) as db:
        for run_id in run_ids:
            snapshot, rows = run_rows(db, run_id, data_root)
            if snapshot["split"] not in ("dev", "frozen_test"):
                raise ValueError(f"unsupported split: {snapshot['split']}")
            finished = db.execute("SELECT finished_at FROM runs WHERE run_id = ?", (run_id,)).fetchone()[0]
            if not finished:
                raise ValueError(f"run is unfinished: {run_id}")
            sanitized_rows = []
            for row in rows:
                sanitized_rows.append({
                    key: row.get(key)
                    for key in ("sample_id", "status", "prediction", "evidence", "actual_arm", "degraded", "cache_hit", "request_count", "label", "human_votes", "num_human_votes", "human_agreement", "missing_reason")
                } | {"request": sanitize_request(row.get("request")), "result": sanitize_result(row.get("result") or {})})
            snapshot_fields = {
                key: snapshot.get(key)
                for key in ("arm", "split", "started_at", "finished_at", "index_sha256", "sample_ids", "deployment", "model", "prompt", "prompt_version", "image_max_edge", "max_attempts", "timeout_seconds")
            }
            exported.append({"run_id": run_id, "split": snapshot["split"], "finished_at": finished,
                             "snapshot": snapshot_fields, "rows": sanitized_rows})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "schema_version": 1, "mode": "historical_replay_demo",
        "description": "Real JudgeGate result summaries with image and infrastructure fields removed.",
        "source": {"dataset_revision": "22d6445550c1b4418110f1bd0f277d75ac1b4bd6", "image_distribution": "excluded"},
        "runs": exported,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=os.environ.get("JUDGEGATE_WORKSPACE"), required=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", action="append", dest="run_ids")
    args = parser.parse_args()
    if not args.workspace:
        parser.error("provide --workspace or set JUDGEGATE_WORKSPACE")
    export(Path(args.workspace).expanduser().resolve(), args.output.expanduser().resolve(), args.run_ids or DEFAULT_RUNS)


if __name__ == "__main__":
    main()
