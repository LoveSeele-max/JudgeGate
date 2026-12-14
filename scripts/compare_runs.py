"""Compare two saved runs from the same split against public Subjects2k labels."""

import argparse
import json
import os
import sqlite3
from pathlib import Path

from judgegate.experiments import run_description
from judgegate.metrics.evaluation import (
    LABEL_MISSING_REASONS,
    REGRESSION_CHANGES,
    binary_metrics,
    compare_predictions,
)
from judgegate.metrics.runs import comparison_scope, run_rows
from judgegate.storage.repository import open_database, run_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=os.environ.get("JUDGEGATE_WORKSPACE"))
    parser.add_argument("--old", required=True, help="baseline run ID")
    parser.add_argument("--new", required=True, help="candidate run ID")
    parser.add_argument("--output", type=Path, help="write Markdown report to this path")
    args = parser.parse_args()
    if args.workspace is None:
        parser.error("provide --workspace or set JUDGEGATE_WORKSPACE")
    workspace = args.workspace.expanduser().resolve()
    data = workspace / "datasets" / "subjects2k" / "week1"
    try:
        with open_database(workspace / "db" / "judgegate.sqlite", readonly=True) as db:
            if run_snapshot(db, args.old)["split"] != run_snapshot(db, args.new)["split"]:
                raise ValueError("cannot compare runs from different splits")
            old_snapshot, old_rows = run_rows(db, args.old, data)
            new_snapshot, new_rows = run_rows(db, args.new, data)
            old_rows, new_rows = comparison_scope(old_snapshot, old_rows, new_snapshot, new_rows)
            comparison = compare_predictions(old_rows, new_rows)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))
    old_metrics, new_metrics = binary_metrics(old_rows), binary_metrics(new_rows)
    counts = comparison["counts"]
    lines = [
        f"# {'Dev' if new_snapshot['split'] == 'dev' else 'Frozen Test'} 回归报告", "",
        f"| 指标 | {args.old} | {args.new} |", "|---|---:|---:|",
        f"| 版本 | {run_description(args.old, old_snapshot)} | {run_description(args.new, new_snapshot)} |",
        f"| Prompt | {json.dumps(old_snapshot['prompt'], ensure_ascii=False)} | {json.dumps(new_snapshot['prompt'], ensure_ascii=False)} |",
        f"| 样本数 / 可评分 | {old_metrics['total']} / {old_metrics['scored']} | {new_metrics['total']} / {new_metrics['scored']} |",
        f"| Accuracy | {fmt(old_metrics['accuracy'])} | {fmt(new_metrics['accuracy'])} |",
        f"| Precision / PASS Recall / FAIL Recall / F1 | {rates(old_metrics)} | {rates(new_metrics)} |",
        f"| TP / TN / FP / FN | {old_metrics['tp']} / {old_metrics['tn']} / {old_metrics['fp']} / {old_metrics['fn']} | {new_metrics['tp']} / {new_metrics['tn']} / {new_metrics['fp']} / {new_metrics['fn']} |",
        f"| 标签正 / 负 | {old_metrics['positive_labels']} / {old_metrics['negative_labels']} | {new_metrics['positive_labels']} / {new_metrics['negative_labels']} |",
        f"| 未评分 / ERROR / 降级 | {old_metrics['unscored']} / {old_metrics['prediction_errors']} / {old_metrics['degraded']} | {new_metrics['unscored']} / {new_metrics['prediction_errors']} / {new_metrics['degraded']} |",
        "", "## 回归账本", "",
        f"可比较 {counts['comparable']} 条，救回总数 {counts['rescued']}，改坏总数 {counts['damaged']}，"
        f"共同错误 {counts['shared_error']}，共同正确 {counts['shared_correct']}，净收益 {counts['net_gain']}，"
        f"新版严格成功 {counts['strict_new_success']}/{len(new_rows)}。",
        "",
        "，".join(f"{label} {counts[key]}" for key, label in REGRESSION_CHANGES.items()) + "。",
        "", "| sample_id | 标签 | 肯定票 / 总票 | 旧预测 | 新预测 | 分类 | 未计分原因 |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    lines.extend(
        f"| {item['sample_id']} | {show(item.get('label'))} | {votes(item['new'] or item['old'])} | "
        f"{pred(item['old'])} | {pred(item['new'])} | {REGRESSION_CHANGES.get(item['category'], item['category'])} | "
        f"{LABEL_MISSING_REASONS.get((item['new'] or item['old']).get('missing_reason'), '—')} |"
        for item in comparison["details"]
    )
    report = "\n".join(lines) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    return 0


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def rates(metrics):
    if not metrics["scored"]:
        return "未计分"
    return " / ".join(fmt(metrics[key]) for key in ("precision", "recall", "fail_recall", "f1"))


def show(value):
    return "未计分" if value is None else str(value)


def pred(row):
    return row["status"] if row else "无结果"


def votes(row):
    if row is None or row.get("human_votes") is None:
        return "—"
    return f"{sum(vote == 1 for vote in row['human_votes'])}/{row.get('num_human_votes') or len(row['human_votes'])}"


if __name__ == "__main__":
    raise SystemExit(main())
