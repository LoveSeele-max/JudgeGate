"""Compare two saved Dev runs against the public Subjects2k labels."""

import argparse
import json
import os
from pathlib import Path

from judgegate.metrics.evaluation import binary_metrics, compare_predictions
from judgegate.metrics.runs import run_rows
from judgegate.storage.repository import open_database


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
        with open_database(workspace / "db" / "judgegate.sqlite") as db:
            old_snapshot, old_rows = run_rows(db, args.old, data)
            new_snapshot, new_rows = run_rows(db, args.new, data)
            comparison = compare_predictions(old_rows, new_rows)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    old_metrics, new_metrics = binary_metrics(old_rows), binary_metrics(new_rows)
    counts = comparison["counts"]
    lines = [
        "# Dev 回归报告", "",
        f"| 指标 | {args.old} | {args.new} |", "|---|---:|---:|",
        f"| Prompt | {json.dumps(old_snapshot['prompt'], ensure_ascii=False)} | {json.dumps(new_snapshot['prompt'], ensure_ascii=False)} |",
        f"| 样本数 / 可评分 | {old_metrics['total']} / {old_metrics['scored']} | {new_metrics['total']} / {new_metrics['scored']} |",
        f"| Accuracy | {fmt(old_metrics['accuracy'])} | {fmt(new_metrics['accuracy'])} |",
        f"| Precision / PASS Recall / FAIL Recall / F1 | {fmt(old_metrics['precision'])} / {fmt(old_metrics['recall'])} / {fmt(old_metrics['fail_recall'])} / {fmt(old_metrics['f1'])} | {fmt(new_metrics['precision'])} / {fmt(new_metrics['recall'])} / {fmt(new_metrics['fail_recall'])} / {fmt(new_metrics['f1'])} |",
        f"| TP / TN / FP / FN | {old_metrics['tp']} / {old_metrics['tn']} / {old_metrics['fp']} / {old_metrics['fn']} | {new_metrics['tp']} / {new_metrics['tn']} / {new_metrics['fp']} / {new_metrics['fn']} |",
        f"| 标签正 / 负 | {old_metrics['positive_labels']} / {old_metrics['negative_labels']} | {new_metrics['positive_labels']} / {new_metrics['negative_labels']} |",
        f"| 未评分 / ERROR / 降级 | {old_metrics['unscored']} / {old_metrics['prediction_errors']} / {old_metrics['degraded']} | {new_metrics['unscored']} / {new_metrics['prediction_errors']} / {new_metrics['degraded']} |",
        "", "## 回归账本", "",
        f"配对可比较 {counts['comparable']} 条，救回漏放 {counts.get('rescued_miss', 0)} 条，改坏 {counts.get('new_false_reject', 0) + counts.get('new_miss', 0)} 条（新增误拦 {counts.get('new_false_reject', 0)}，新增漏放 {counts.get('new_miss', 0)}），共同错误 {counts.get('shared_error', 0)} 条，共同正确 {counts.get('shared_correct', 0)} 条，净变化 {counts['net_gain']} 条。",
        "", "| sample_id | 标签 | 肯定票 / 总票 | 旧预测 | 新预测 | 分类 |", "|---|---:|---:|---:|---:|---|",
    ]
    lines.extend(
        f"| {item['sample_id']} | {show(item.get('label'))} | {votes(item.get('new') or item.get('old'))} | {pred(item.get('old'))} | {pred(item.get('new'))} | {item['category']} |"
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


def show(value):
    return "—" if value is None else str(value)


def pred(row):
    value = row.get("prediction") if row else None
    return "ERROR" if value is None else "PASS" if value == 1 else "FAIL"


def votes(row):
    if row is None or row.get("human_votes") is None:
        return "—"
    return f"{sum(vote == 1 for vote in row['human_votes'])}/{row.get('num_human_votes') or len(row['human_votes'])}"


if __name__ == "__main__":
    raise SystemExit(main())
