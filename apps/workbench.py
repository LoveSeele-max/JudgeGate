"""Read-only Streamlit workbench for complete historical Dev runs."""

import difflib
import json
import os
import sqlite3
from pathlib import Path

import streamlit as st

from judgegate.metrics.evaluation import binary_metrics, compare_predictions
from judgegate.metrics.runs import complete_dev_runs, run_costs


def percent(value):
    return "N/A" if value is None else f"{value:.1%}"


def number(value):
    return "N/A" if value is None else f"{value:,.0f}"


def seconds(value):
    return "N/A" if value is None else f"{value:.2f} s"


def prediction(row):
    if row is None or row.get("prediction") is None:
        return "ERROR / 无结果"
    return "PASS" if row["prediction"] else "FAIL"


def positive_votes(row):
    return sum(vote == 1 for vote in row.get("human_votes") or [])


def vote_summary(row):
    votes = row.get("human_votes")
    if votes is None:
        return "N/A"
    total = row.get("num_human_votes") or len(votes)
    return f"{sum(vote == 1 for vote in votes)}/{total}"


def prompt_variant(snapshot):
    prompt = snapshot.get("prompt", "")
    return "严格身份负结果实验" if "same specific subject" in prompt else "当前主基线" if snapshot.get("arm") == "v3_crop_only" else snapshot.get("arm", "未知")


def image_artifact(workspace, relative_path):
    root = (workspace / "artifacts").resolve()
    path = (root / relative_path).resolve()
    return path if path.is_relative_to(root) and path.is_file() else None


st.set_page_config(page_title="JudgeGate · Dev 回归工作台", layout="wide")
st.title("JudgeGate · Dev 回归工作台")

workspace_value = os.environ.get("JUDGEGATE_WORKSPACE")
if not workspace_value:
    st.error("请设置 JUDGEGATE_WORKSPACE 指向 JudgeGate-day0 工作区。")
    st.stop()

workspace = Path(workspace_value).expanduser().resolve()
data_root = workspace / "datasets" / "subjects2k" / "week1"
database_path = workspace / "db" / "judgegate.sqlite"
if not database_path.is_file():
    st.error(f"运行数据库不存在：{database_path}")
    st.stop()

try:
    database_uri = f"{database_path.as_uri()}?mode=ro"
    with sqlite3.connect(database_uri, uri=True) as db:
        db.row_factory = sqlite3.Row
        runs = complete_dev_runs(db, data_root)
except (OSError, sqlite3.Error, ValueError) as error:
    st.error(f"读取 Dev 运行失败：{error}")
    st.stop()

if not runs:
    st.info("没有已完成且结果齐全的 Dev 批次。")
    st.stop()

run_by_id = {run["run_id"]: run for run in runs}
run_ids = list(run_by_id)
baseline_candidates = [run_id for run_id in run_ids if run_by_id[run_id]["snapshot"].get("arm") == "v3_crop_only" and "same specific subject" not in run_by_id[run_id]["snapshot"].get("prompt", "")]
experiment_candidates = [run_id for run_id in run_ids if "same specific subject" in run_by_id[run_id]["snapshot"].get("prompt", "")]
default_old = baseline_candidates[0] if baseline_candidates else run_ids[-1]
default_new = experiment_candidates[0] if experiment_candidates else run_ids[0]

st.sidebar.caption("只读历史 Dev 数据")
old_id = st.sidebar.selectbox("回归基线", run_ids, index=run_ids.index(default_old), format_func=lambda run_id: f"{run_id} · {prompt_variant(run_by_id[run_id]['snapshot'])}")
new_id = st.sidebar.selectbox("候选版本", run_ids, index=run_ids.index(default_new), format_func=lambda run_id: f"{run_id} · {prompt_variant(run_by_id[run_id]['snapshot'])}")
old_run, new_run = run_by_id[old_id], run_by_id[new_id]
old_rows, new_rows = old_run["rows"], new_run["rows"]
comparison = compare_predictions(old_rows, new_rows)
counts = comparison["counts"]

overview_tab, regression_tab, evidence_tab, cost_tab = st.tabs(["实验总览", "版本回归", "证据回放", "工程成本"])

with overview_tab:
    st.subheader("完整 Dev 批次")
    st.caption(f"加载 {len(runs)} 组完整批次。未完成或结果条数不匹配的运行不计入。")
    summary_rows = []
    for run in runs:
        snapshot = run["snapshot"]
        metrics = binary_metrics(run["rows"])
        summary_rows.append({
            "Run ID": run["run_id"], "版本": prompt_variant(snapshot), "实验臂": snapshot.get("arm"),
            "样本": metrics["total"], "Accuracy": percent(metrics["accuracy"]),
            "Precision": percent(metrics["precision"]), "PASS Recall": percent(metrics["recall"]),
            "F1": percent(metrics["f1"]), "False PASS": metrics["fp"],
            "False FAIL": metrics["fn"], "FAIL Recall": percent(metrics["fail_recall"]),
            "TP": metrics["tp"], "TN": metrics["tn"], "FP": metrics["fp"], "FN": metrics["fn"],
        })
    st.dataframe(summary_rows, width="stretch", hide_index=True)

    st.subheader("所选版本混淆矩阵")
    matrix_metrics = binary_metrics(new_rows)
    st.dataframe([
        {"真实标签": "PASS / 1", "预测 PASS": matrix_metrics["tp"], "预测 FAIL": matrix_metrics["fn"]},
        {"真实标签": "FAIL / 0", "预测 PASS": matrix_metrics["fp"], "预测 FAIL": matrix_metrics["tn"]},
    ], width="content", hide_index=True)

with regression_tab:
    st.subheader("回归账本")
    rescued = counts.get("rescued_miss", 0) + counts.get("rescued_false_reject", 0)
    damaged = counts.get("new_false_reject", 0) + counts.get("new_miss", 0)
    metric_columns = st.columns(5)
    metric_columns[0].metric("救回总数", rescued)
    metric_columns[1].metric("改坏总数", damaged)
    metric_columns[2].metric("净收益", counts["net_gain"])
    metric_columns[3].metric("共同正确", counts.get("shared_correct", 0))
    metric_columns[4].metric("共同错误", counts.get("shared_error", 0))
    st.dataframe([
        {"变化类型": "纠正漏放", "数量": counts.get("rescued_miss", 0)},
        {"变化类型": "纠正误拦", "数量": counts.get("rescued_false_reject", 0)},
        {"变化类型": "新增漏放", "数量": counts.get("new_miss", 0)},
        {"变化类型": "新增误拦", "数量": counts.get("new_false_reject", 0)},
    ], width="content", hide_index=True)

    categories = sorted({item["category"] for item in comparison["details"]})
    selected_categories = st.multiselect("账本筛选", categories, default=categories)
    visible_items = [item for item in comparison["details"] if item["category"] in selected_categories]
    st.dataframe([
        {
            "sample_id": item["sample_id"], "官方标签": item.get("label"),
            "肯定票 / 总票": vote_summary(item.get("new") or item.get("old")),
            "旧预测": prediction(item.get("old")), "新预测": prediction(item.get("new")),
            "分类": item["category"],
        }
        for item in visible_items
    ], width="stretch", hide_index=True)

with evidence_tab:
    st.subheader("单条证据回放")
    evidence_ids = [row["sample_id"] for row in new_rows if row.get("sample") is not None]
    selected_id = st.selectbox("Dev 图对", evidence_ids)
    before = next((row for row in old_rows if row["sample_id"] == selected_id), None)
    after = next((row for row in new_rows if row["sample_id"] == selected_id), None)
    selected_row = after or before
    sample = selected_row.get("sample")
    st.caption(f"标签 {selected_row.get('label') if selected_row.get('label') is not None else '未计分'} · 肯定票 {vote_summary(selected_row)}")

    image_columns = st.columns(2)
    for column, title, image_ref in (
        (image_columns[0], "Reference", sample.reference),
        (image_columns[1], "Test", sample.test),
    ):
        with column:
            st.markdown(f"**{title}**")
            image_path = (data_root / image_ref.path).resolve()
            if image_path.is_relative_to(data_root.resolve()) and image_path.is_file():
                st.image(str(image_path), width="stretch")
            else:
                st.warning("原图缺失或路径无效。")

    version_columns = st.columns(2)
    for column, run_id, detail in ((version_columns[0], old_id, before), (version_columns[1], new_id, after)):
        with column:
            st.markdown(f"**{prompt_variant(run_by_id[run_id]['snapshot'])}**")
            if detail is None:
                st.warning("该运行没有这条样本结果。")
                continue
            st.write(f"判决 {prediction(detail)} · 工具 {detail.get('actual_arm')}")
            st.write(detail.get("evidence") or "无模型判决理由")
            request = detail.get("request") or {}
            tool_data = request.get("tools") or {}
            for role in ("reference", "test"):
                tool = tool_data.get(role) or {}
                overlay = image_artifact(workspace, f"{tool['path']}/overlay.png") if tool.get("path") else None
                if overlay:
                    bbox = tool.get("bbox")
                    st.image(str(overlay), caption=f"{role} Mask / BBox {bbox or 'N/A'}", width=360)
            crop = tool_data.get("crop") or {}
            crop_image = image_artifact(workspace, crop["path"]) if crop.get("path") else None
            if crop_image:
                st.image(str(crop_image), caption="主体裁图对", width=600)
            metric = tool_data.get("metric") or {}
            st.caption(f"DINOv2 cosine raw {metric.get('cosine_raw', 'N/A')} · masked {metric.get('cosine_masked', 'N/A')}")
            cost = run_costs([detail])
            st.caption(f"本条实际请求 {detail.get('request_count', 0)} · 重试 {cost['retries']} · Token {number(cost['tokens'])} · 延迟 {seconds(cost['latency_total_seconds'])}")

    before_prompt = ((before or {}).get("request") or {}).get("prompt", "")
    after_prompt = ((after or {}).get("request") or {}).get("prompt", "")
    st.markdown("**Prompt 差异**")
    prompt_diff = "\n".join(difflib.unified_diff(
        before_prompt.splitlines(), after_prompt.splitlines(),
        fromfile=old_id, tofile=new_id, lineterm="",
    ))
    st.code(prompt_diff or "Prompt 无差异", language="diff")

with cost_tab:
    st.subheader("实际工程成本")
    cost_rows = []
    for run in runs:
        cost = run_costs(run["rows"])
        cost_rows.append({
            "Run ID": run["run_id"], "版本": prompt_variant(run["snapshot"]),
            "实际请求": cost["requests"], "重试": cost["retries"],
            "Token": number(cost["tokens"]),
            "裁判缓存命中": f"{cost['judge_cache_hits']}/{cost['judge_cache_lookups']} ({percent(cost['judge_cache_rate'])})" if cost["judge_cache_lookups"] else "N/A",
            "视觉工具缓存命中": f"{cost['tool_cache_hits']}/{cost['tool_cache_lookups']} ({percent(cost['tool_cache_rate'])})" if cost["tool_cache_lookups"] else "N/A",
            "VLM 延迟合计": seconds(cost["latency_total_seconds"]),
            "VLM 平均尝试延迟": seconds(cost["latency_mean_seconds"]),
        })
    st.dataframe(cost_rows, width="stretch", hide_index=True)
    st.caption("请求、Token 和延迟仅计入本次实际发出的 VLM 尝试。缓存复用不重复计费。延迟为记录的单次 VLM 尝试耗时，不含本地工具处理。")
