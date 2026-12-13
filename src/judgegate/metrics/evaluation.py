"""Score saved predictions against the dataset's external Dev labels."""

import json
from pathlib import Path

REGRESSION_CHANGES = {
    "rescued_miss": "纠正漏放",
    "rescued_false_reject": "纠正误拦",
    "new_false_reject": "新增误拦",
    "new_miss": "新增漏放",
}
LABEL_MISSING_REASONS = {
    "missing_external_label_file": "缺少公开标签文件 labels_external.jsonl",
    "missing_external_label": "公开标签索引缺少该样本",
}


def load_external_labels(path: Path) -> dict[str, dict]:
    labels = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON") from error
            sample_id = record.get("sample_id")
            label = record.get("binary_label")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"{path.name}:{line_number}: missing sample_id")
            if type(label) is not int or label not in (0, 1):
                raise ValueError(f"{path.name}:{line_number}: binary_label must be 0 or 1")
            if sample_id in labels:
                raise ValueError(f"{path.name}:{line_number}: duplicate sample ID {sample_id}")
            labels[sample_id] = record
    if not labels:
        raise ValueError(f"{path.name}: no external labels")
    return labels


def align_predictions(predictions: dict[str, dict], labels: dict[str, dict] | None) -> list[dict]:
    """Join by ID, independent of file ordering, retaining unmatched predictions."""
    rows = []
    available = labels or {}
    for sample_id, prediction in predictions.items():
        label_record = available.get(sample_id)
        row = {"sample_id": sample_id, **prediction}
        row["label"] = label_record.get("binary_label") if label_record else None
        row["human_votes"] = label_record.get("human_votes") if label_record else None
        row["num_human_votes"] = label_record.get("num_human_votes") if label_record else None
        row["human_agreement"] = label_record.get("human_agreement") if label_record else None
        row["missing_reason"] = None if label_record else (
            "missing_external_label_file" if labels is None else "missing_external_label"
        )
        rows.append(row)
    return rows


def binary_metrics(rows: list[dict]) -> dict:
    scored = [row for row in rows if row.get("label") in (0, 1) and row.get("prediction") in (0, 1)]
    tp = sum(row["label"] == row["prediction"] == 1 for row in scored)
    tn = sum(row["label"] == row["prediction"] == 0 for row in scored)
    fp = sum(row["label"] == 0 and row["prediction"] == 1 for row in scored)
    fn = sum(row["label"] == 1 and row["prediction"] == 0 for row in scored)
    count = len(scored)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fail_recall = tn / (tn + fp) if tn + fp else 0.0
    return {
        "total": len(rows), "scored": count,
        "unscored": len(rows) - count,
        "positive_labels": sum(row.get("label") == 1 for row in rows),
        "negative_labels": sum(row.get("label") == 0 for row in rows),
        "prediction_errors": sum(row.get("status") == "ERROR" for row in rows),
        "accuracy": (tp + tn) / count if count else None,
        "precision": precision, "recall": recall, "fail_recall": fail_recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "degraded": sum(bool(row.get("degraded")) for row in rows),
    }


def compare_predictions(old_rows: list[dict], new_rows: list[dict]) -> dict:
    old = {row["sample_id"]: row for row in old_rows}
    new = {row["sample_id"]: row for row in new_rows}
    if len(old) != len(old_rows) or len(new) != len(new_rows):
        raise ValueError("duplicate sample IDs in comparison input")
    details = []
    counts = {name: 0 for name in (
        *REGRESSION_CHANGES, "shared_error", "shared_correct",
        "old_error", "new_error", "missing_old", "missing_new", "unscored", "changed",
    )}
    for sample_id in sorted(old.keys() | new.keys()):
        before, after = old.get(sample_id), new.get(sample_id)
        if before is None or after is None:
            category = "missing_old" if before is None else "missing_new"
            counts[category] += 1
            details.append({
                "sample_id": sample_id, "label": (after or before).get("label"),
                "category": category, "old": before, "new": after,
            })
            continue
        label = before.get("label")
        if label != after.get("label"):
            raise ValueError(f"label mismatch for {sample_id}")
        old_prediction, new_prediction = before.get("prediction"), after.get("prediction")
        if old_prediction != new_prediction:
            counts["changed"] += 1
        if old_prediction is None:
            category = "old_error"
        elif new_prediction is None:
            category = "new_error"
        elif label not in (0, 1):
            category = "unscored"
        elif old_prediction == label and new_prediction == label:
            category = "shared_correct"
        elif old_prediction != label and new_prediction == label:
            category = "rescued_miss" if label == 0 else "rescued_false_reject"
        elif old_prediction == label and new_prediction != label:
            category = "new_false_reject" if label == 1 else "new_miss"
        else:
            category = "shared_error"
        counts[category] = counts.get(category, 0) + 1
        details.append({"sample_id": sample_id, "label": label, "category": category, "old": before, "new": after})
    counts["rescued"] = counts["rescued_miss"] + counts["rescued_false_reject"]
    counts["damaged"] = counts["new_false_reject"] + counts["new_miss"]
    counts["comparable"] = counts["rescued"] + counts["damaged"] + counts["shared_correct"] + counts["shared_error"]
    counts["net_gain"] = counts["rescued"] - counts["damaged"]
    counts["strict_new_success"] = sum(
        row.get("label") in (0, 1)
        and row.get("prediction") == row["label"]
        and row.get("status") == ("PASS" if row["label"] == 1 else "FAIL")
        and not row.get("degraded")
        for row in new_rows
    )
    return {"counts": counts, "details": details}
