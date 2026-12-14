"""Validate and summarize four saved Dev cache experiments without inference."""

import argparse
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path
from statistics import mean, median, quantiles

from judgegate.metrics.runs import run_costs
from judgegate.storage.repository import open_database

GROUPS = "ABCD"


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_group(db, workspace, entry):
    group, run_id = entry["group"], entry["run_id"]
    record = db.execute("SELECT snapshot, finished_at FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if record is None or not record["finished_at"]:
        raise ValueError(f"group {group} needs a finished run")
    snapshot = json.loads(record["snapshot"])
    if snapshot["split"] != "dev" or snapshot["arm"] != "v3_crop_only":
        raise ValueError(f"group {group} must be a Dev v3_crop_only run")
    rows = {}
    for result in db.execute("SELECT * FROM run_results WHERE run_id = ?", (run_id,)):
        row = dict(result)
        for field in ("request", "result"):
            row[field] = json.loads(row[field])
        rows[row["sample_id"]] = row
    ids = snapshot["sample_ids"]
    if not rows or len(rows) != len(ids) or rows.keys() != set(ids) or len(rows) != entry["completed"]:
        raise ValueError(f"group {group} results do not match the saved sample list")
    costs = run_costs(list(rows.values()))
    statuses = Counter(row["status"] for row in rows.values())
    degraded = sum("degradation" in ((row["request"] or {}).get("tools") or {}) for row in rows.values())
    if (costs["requests"], costs["judge_cache_hits"], statuses["ERROR"], degraded) != (
        entry["requests"], entry["cache_hits"], entry["errors"], entry["degraded"],
    ):
        raise ValueError(f"group {group} run statistics do not match SQLite")
    if statuses["PASS"] + statuses["FAIL"] != len(rows) or degraded or costs["reused"]:
        raise ValueError(f"group {group} contains invalid, degraded or copied results")

    lookups = {"rmbg": [], "crop": []}
    attempts = []
    for row in rows.values():
        trace = row["request"]["tools"]
        lookups["rmbg"].extend(trace[role]["cache_hit"] for role in ("reference", "test"))
        lookups["crop"].append(trace["crop"]["cache_hit"])
        attempts.extend(row["result"]["attempts"][:row["request_count"]])
    usage = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        counts = [(attempt.get("usage") or {}).get(key) for attempt in attempts]
        usage[key] = sum(counts) if len(counts) == costs["requests"] and all(type(n) is int for n in counts) else None

    timing_path = workspace / f"{group}.timings.jsonl"
    times = []
    if timing_path.exists():
        measured = read_jsonl(timing_path)
        times = [row["elapsed_seconds"] for row in measured]
        if ([row["sample_id"] for row in measured] != ids or any(row["run_id"] != run_id for row in measured)
                or any(not math.isfinite(t) or t < 0 for t in times)):
            raise ValueError(f"group {group} timings do not match the saved sample list")
    stats = {
        **entry,
        "sample_mean_seconds": mean(times) if times else None,
        "sample_p50_seconds": median(times) if times else None,
        "sample_p90_seconds": quantiles(times, n=10, method="inclusive")[-1] if len(times) > 1 else next(iter(times), None),
        "model_request_seconds": costs["latency_total_seconds"] if costs["requests"] else 0.0,
        "retries": costs["retries"],
        "usage": usage,
        "cache": {**{name: [sum(hits), len(hits)] for name, hits in lookups.items()},
                  "vlm": [costs["judge_cache_hits"], costs["judge_cache_lookups"]]},
        "crop_padding": snapshot["tools"]["crop_padding"],
        "status_counts": dict(statuses),
    }
    return snapshot, rows, stats


def compare_groups(groups):
    base, base_rows, base_stats = groups["A"]
    fields = ("index_sha256", "sample_ids", "endpoint", "deployment", "model",
              "image_max_edge", "max_attempts", "timeout_seconds")
    for group, (snapshot, rows, stats) in groups.items():
        padding = 0.2 if group == "D" else 0.1
        if (any(snapshot[key] != base[key] for key in fields)
                or snapshot["tools"] != {**base["tools"], "crop_padding": padding}
                or (snapshot["prompt"] != base["prompt"]) != (group == "C")):
            raise ValueError(f"group {group} snapshot does not match the controlled experiment")
        if group != "A" and stats["cache"]["rmbg"] != [2 * len(rows)] * 2:
            raise ValueError(f"group {group} did not reuse all segmentation results")
        if group in "BC" and stats["cache"]["crop"] != [len(rows)] * 2:
            raise ValueError(f"group {group} did not reuse all crops")

        unchanged_crops = []
        for sample_id, row in rows.items():
            request = row["request"]
            original = base_rows[sample_id]
            original_request = original["request"]
            images, original_images = request["images"], original_request["images"]
            if (len(images) != 3 or images[:2] != original_images[:2]
                    or request["model"] != original_request["model"]
                    or request["parameters"] != original_request["parameters"]
                    or (request["prompt"] != original_request["prompt"]) != (group == "C")):
                raise ValueError(f"group {group} changed an unexpected request field for {sample_id}")
            if group in "BC" and images != original_images:
                raise ValueError(f"group {group} changed the crop request for {sample_id}")
            if group == "B" and (row["request_count"] or not row["cache_hit"] or row["result"] != original["result"]):
                raise ValueError(f"group B did not replay the saved judgment for {sample_id}")
            if group == "D":
                if request["tools"]["crop"]["path"] == original_request["tools"]["crop"]["path"]:
                    raise ValueError(f"group D reused the original crop key for {sample_id}")
                if images[2]["sent_sha256"] == original_images[2]["sent_sha256"]:
                    unchanged_crops.append(sample_id)
                    if not row["cache_hit"]:
                        raise ValueError(f"group D missed an unchanged request for {sample_id}")
        if group == "D":
            stats["unchanged_crop_payload_ids"] = sorted(unchanged_crops)
        elapsed = stats["elapsed_seconds"]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"group {group} has invalid batch duration")
        stats["speedup_from_a"] = base_stats["elapsed_seconds"] / elapsed
        stats["requests_saved_from_a"] = base_stats["requests"] - stats["requests"]
        yield stats


def summarize(workspace):
    history = read_jsonl(workspace / "runs.jsonl")
    if [row["group"] for row in history] != list(GROUPS) or len({row["run_id"] for row in history}) != len(GROUPS):
        raise ValueError("runs.jsonl must contain four distinct runs in A, B, C, D order")
    with open_database(workspace / "db/judgegate.sqlite", readonly=True) as db:
        groups = {row["group"]: read_group(db, workspace, row) for row in history}
    return list(compare_groups(groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="existing performance workspace")
    args = parser.parse_args()
    try:
        for row in summarize(args.workspace.expanduser().resolve()):
            print(json.dumps(row, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
