"""Streamlit workbench for Dev experiments and read-only evaluation replay."""

import difflib
import hashlib
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import streamlit as st

from judgegate.experiments import DEV_ARMS, STRICT_RUN, V3_RUN, run_description
from judgegate.demo import load_export
from judgegate.metrics.evaluation import (
    LABEL_MISSING_REASONS,
    REGRESSION_CHANGES,
    binary_metrics,
    compare_predictions,
)
from judgegate.metrics.runs import comparison_scope, complete_runs, run_costs
from judgegate.pipeline.dev_jobs import dev_data, retry_failed_job, start_worker, submit_rerun, web_jobs, worker_active
from judgegate.storage.repository import open_database


def percent(value):
    return "N/A" if value is None else f"{value:.1%}"


def number(value):
    return "N/A" if value is None else f"{value:,.0f}"


def seconds(value):
    return "N/A" if value is None else f"{value:.2f} s"


CATEGORY_LABELS = {
    **REGRESSION_CHANGES,
    "shared_correct": "共同正确",
    "shared_error": "共同错误",
    "old_error": "旧版无有效输出",
    "new_error": "新版无有效输出",
    "missing_old": "旧版缺少样本",
    "missing_new": "新版缺少样本",
    "unscored": "未计分",
}


def category_label(category):
    return CATEGORY_LABELS.get(category, category)


def experiment_label(run):
    """Use arm and prompt version so labels work with new Run IDs."""
    snapshot = run["snapshot"]
    arm = snapshot.get("arm")
    prompt_version = snapshot.get("prompt_version") or ""
    prompt_hash = hashlib.sha256((snapshot.get("prompt") or "").encode()).hexdigest()
    if arm == "v1_direct":
        return "V1"
    if arm == "v4_crop_metric":
        return "V4"
    if arm == "v3_crop_only" and (
        prompt_version == "identity_v2_specific_subject"
        or prompt_hash == "3a65b7581c670425288d440c7825f62879051efcefd5fe3e4895bdc2e611c87e"
    ):
        return "严格身份 V3"
    if arm == "v3_crop_only":
        return "原版 V3"
    return arm or "历史运行"


def run_option(run):
    return f"{experiment_label(run)} · {run['run_id']}"


def default_comparison_ids(runs):
    """Prefer V1 to original V3, then choose two distinct available runs."""
    by_label = {}
    for run in runs:
        by_label.setdefault(experiment_label(run), run["run_id"])
    if "V1" in by_label and "原版 V3" in by_label:
        return by_label["V1"], by_label["原版 V3"]
    ids = [run["run_id"] for run in runs]
    if len(ids) >= 2:
        return ids[0], ids[1]
    return (ids[0], ids[0]) if ids else (None, None)


def prediction(row):
    if row is None:
        return "无结果"
    if row.get("prediction") is None:
        return row["status"]
    return "PASS" if row["prediction"] else "FAIL"


def vote_summary(row):
    votes = row.get("human_votes")
    if votes is None:
        return "N/A"
    total = row.get("num_human_votes") or len(votes)
    return f"{sum(vote == 1 for vote in votes)}/{total}"


def image_artifact(workspace, relative_path):
    root = (workspace / "artifacts").resolve()
    path = (root / relative_path).resolve()
    return path if path.is_relative_to(root) and path.is_file() else None


def rerun_form(workspace, runs):
    baseline_ids = [
        run_id for run_id, run in runs.items()
        if run["full"] and run["snapshot"]["arm"] in DEV_ARMS
    ]
    if not baseline_ids:
        st.info("需要一组完整的 V1、V3 或 V4 Dev 基线。")
        return
    baseline = st.selectbox(
        "重跑基线", baseline_ids, index=baseline_ids.index(V3_RUN) if V3_RUN in baseline_ids else 0,
        format_func=lambda run_id: run_description(run_id, runs[run_id]["snapshot"]),
    )
    snapshot = runs[baseline]["snapshot"]
    scope = st.radio("运行范围", ["完整 Dev", "单条 Dev"], horizontal=True)
    with st.form("dev_rerun"):
        sample_id = st.selectbox("指定 Dev 样本", snapshot["sample_ids"]) if scope == "单条 Dev" else None
        st.caption(f"运行 {1 if scope == '单条 Dev' else len(snapshot['sample_ids'])} 对 Dev 图像，沿用基线模型和工具配置。")
        prompt = st.text_area("Prompt 副本", value=snapshot["prompt"], key=f"prompt_{baseline}", height=160)
        if st.form_submit_button("提交 Dev 重跑"):
            try:
                st.session_state["job_id"] = submit_rerun(workspace, baseline, prompt, sample_id)
            except (OSError, ValueError, sqlite3.Error) as error:
                st.error(f"提交失败 · {error}")


@st.fragment(run_every=2)
def job_progress(workspace, database_path):
    with open_database(database_path, readonly=True) as db:
        jobs = web_jobs(db)
    if not jobs:
        return
    job_ids = [job["run_id"] for job in jobs]
    latest = st.session_state.pop("job_id", None)
    if latest in job_ids:
        st.session_state["selected_job"] = latest
    run_id = st.selectbox("网页任务", job_ids, key="selected_job")
    job = next(job for job in jobs if job["run_id"] == run_id)
    snapshot = json.loads(job["snapshot"])
    retry_of = snapshot.get("retry_of_run_id")
    if retry_of:
        st.caption(f"重试来源 · {retry_of}")
    total = len(snapshot["sample_ids"])
    active = worker_active(workspace, run_id)
    if job["finished_at"]:
        status = "已结束，有错误" if job["errors"] else "已完成"
    else:
        status = "运行中" if active else "已中断或启动失败"
    st.progress(job["completed"] / total, text=f"{status} · {job['completed']}/{total}")
    successful = job["completed"] - job["errors"]
    st.caption(
        f"判决成功 {successful}/{total} · ERROR {job['errors']} · 实际请求 {job['requests']} "
        f"· 复用成功结果 {job['reused']} · 裁判缓存命中 {job['cache_hits']}"
    )
    if job["finished_at"] and st.button("打开新旧结果对比"):
        st.session_state["open_comparison"] = (retry_of or snapshot["baseline_run_id"], run_id)
        st.rerun()
    if job["finished_at"] and job["errors"]:
        retry = next(
            (other["run_id"] for other in jobs if json.loads(other["snapshot"]).get("retry_of_run_id") == run_id),
            None,
        )
        if retry:
            if st.button("查看重试任务", key=f"view_retry_{run_id}"):
                st.session_state["job_id"] = retry
                st.rerun()
        elif st.button("重试失败样本", key=f"retry_{run_id}"):
            try:
                st.session_state["job_id"] = retry_failed_job(workspace, run_id)
                st.rerun()
            except (OSError, ValueError, sqlite3.Error) as error:
                st.error(f"重试失败 · {error}")
    if not job["finished_at"] and not active:
        st.caption(f"任务日志位于 runs/{run_id}/worker.log")
        if st.button("继续该任务"):
            try:
                start_worker(workspace, run_id)
                st.rerun()
            except (OSError, ValueError, sqlite3.Error) as error:
                st.error(f"启动失败 · {error}")


def demo_run_description(run):
    snapshot = run["snapshot"]
    return f"{run_option(run)} · {snapshot.get('model', '模型信息未提供')}"


def render_demo(export_path):
    """Render a read-only replay without opening a project workspace."""
    try:
        runs = load_export(export_path)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        st.error(f"演示记录读取失败 · {error}")
        st.stop()
    st.title("JudgeGate · 历史实验回放 / DEMO")
    st.info("历史实验回放 / DEMO · 只读 · 不调用模型、不读取正式数据库、不加载图片")
    split = st.sidebar.selectbox("数据划分", ["Dev", "Frozen Test"])
    split_key = "dev" if split == "Dev" else "frozen_test"
    available = [run for run in runs if run["snapshot"].get("split") == split_key]
    if not available:
        st.warning(f"演示记录中没有 {split} 批次。")
        return
    by_id = {run["run_id"]: run for run in available}
    ids = list(by_id)
    default_old, default_new = default_comparison_ids(available)
    if len(ids) == 1:
        st.sidebar.warning("当前数据划分只有一组可用运行，无法形成版本对比。")
    old_id = st.sidebar.selectbox(
        "回归基线", ids, index=ids.index(default_old),
        format_func=lambda value: demo_run_description(by_id[value]), key=f"demo_old_{split_key}",
    )
    new_id = st.sidebar.selectbox(
        "候选版本", ids, index=ids.index(default_new),
        format_func=lambda value: demo_run_description(by_id[value]), key=f"demo_new_{split_key}",
    )
    old, new = by_id[old_id], by_id[new_id]
    old_rows, new_rows = old["rows"], new["rows"]
    comparison = compare_predictions(old_rows, new_rows)
    counts = comparison["counts"]
    overview_tab, regression_tab, evidence_tab, cost_tab = st.tabs(["实验总览", "版本回归", "证据回放", "工程成本"])

    with overview_tab:
        st.subheader(f"历史 {split} 批次")
        overview = []
        for run in available:
            metrics = binary_metrics(run["rows"])
            overview.append({
                "Run ID": run["run_id"], "版本": demo_run_description(run),
                "样本": metrics["total"], "可评分": metrics["scored"], "Accuracy": percent(metrics["accuracy"]),
                "Precision": percent(metrics["precision"] if metrics["scored"] else None),
                "PASS Recall": percent(metrics["recall"] if metrics["scored"] else None),
                "F1": percent(metrics["f1"] if metrics["scored"] else None),
                "False PASS": metrics["fp"], "False FAIL": metrics["fn"],
                "FAIL Recall": percent(metrics["fail_recall"] if metrics["scored"] else None),
            })
        st.dataframe(overview, width="stretch", hide_index=True)
        metrics = binary_metrics(new_rows)
        if metrics["scored"]:
            st.dataframe([
                {"真实标签": "PASS / 1", "预测 PASS": metrics["tp"], "预测 FAIL": metrics["fn"]},
                {"真实标签": "FAIL / 0", "预测 PASS": metrics["fp"], "预测 FAIL": metrics["tn"]},
            ], width="content", hide_index=True)

    with regression_tab:
        st.subheader("回归账本")
        st.caption("演示包保留真实标签与预测摘要，不提供修改入口。")
        columns = st.columns(5)
        columns[0].metric("救回总数", counts["rescued"])
        columns[1].metric("改坏总数", counts["damaged"])
        columns[2].metric("净收益", counts["net_gain"])
        columns[3].metric("共同正确", counts["shared_correct"])
        columns[4].metric("共同错误", counts["shared_error"])
        categories = sorted({item["category"] for item in comparison["details"]})
        selected = st.multiselect(
            "误判与回归筛选", categories, default=categories,
            format_func=category_label, key=f"demo_categories_{split_key}_{old_id}_{new_id}",
        )
        st.dataframe([
            {"sample_id": item["sample_id"], "官方标签": item.get("label"),
             "肯定票 / 总票": vote_summary(item.get("new") or item.get("old")),
             "旧预测": prediction(item.get("old")), "新预测": prediction(item.get("new")),
             "分类": REGRESSION_CHANGES.get(item["category"], item["category"])}
            for item in comparison["details"] if item["category"] in selected
        ], width="stretch", hide_index=True)

    with evidence_tab:
        st.subheader("单条证据回放")
        ids_with_rows = [row["sample_id"] for row in new_rows]
        selected = st.selectbox("样本", ids_with_rows, key=f"demo_sample_{split_key}_{old_id}_{new_id}")
        before = next((row for row in old_rows if row["sample_id"] == selected), None)
        after = next((row for row in new_rows if row["sample_id"] == selected), None)
        selected_row = after or before
        st.caption(f"标签 {selected_row.get('label', 'N/A')} · 肯定票 {vote_summary(selected_row)}")
        st.warning("演示包未分发第三方原图、Mask、BBox 图片或主体裁图。以下为真实历史请求摘要和模型证据文本。")
        columns = st.columns(2)
        for column, run, row in ((columns[0], old, before), (columns[1], new, after)):
            with column:
                st.markdown(f"**{demo_run_description(run)}**")
                if row is None:
                    st.write("该运行没有此样本结果")
                    continue
                st.write(f"判决 {prediction(row)} · 工具臂 {row.get('actual_arm', 'N/A')}")
                st.write(row.get("evidence") or "无模型判决理由")
                request = row.get("request") or {}
                tools = request.get("tools") or {}
                st.json({
                    "images": request.get("images", []), "parameters": request.get("parameters", {}),
                    "tools": {name: detail for name, detail in tools.items() if name in ("reference", "test", "crop", "metric")},
                    "actual_requests": row.get("request_count", 0),
                })
                st.caption(f"实际请求 {row.get('request_count', 0)} · Token {number(run_costs([row]).get('tokens'))}")
        st.markdown("**Prompt 差异**")
        old_prompt = old["snapshot"].get("prompt", "")
        new_prompt = new["snapshot"].get("prompt", "")
        prompt_diff = "\n".join(difflib.unified_diff(
            old_prompt.splitlines(), new_prompt.splitlines(),
            fromfile=old_id, tofile=new_id, lineterm="",
        ))
        st.code(prompt_diff or "基础 Prompt 相同。视觉输入、裁图或辅助指标的变化见上方请求摘要。", language="diff")

    with cost_tab:
        st.subheader("工程成本")
        st.dataframe([
            {"Run ID": run["run_id"], "版本": demo_run_description(run),
             "实际请求": run_costs(run["rows"])["requests"], "重试": run_costs(run["rows"])["retries"],
             "Token": number(run_costs(run["rows"])["tokens"]),
             "裁判缓存命中": f"{run_costs(run['rows'])['judge_cache_hits']}/{run_costs(run['rows'])['judge_cache_lookups']}",
             "VLM 延迟合计": seconds(run_costs(run["rows"])["latency_total_seconds"])}
            for run in available
        ], width="stretch", hide_index=True)
        st.caption("成本来自真实历史记录，仅用于回放。演示加载期间没有模型请求。")


st.set_page_config(page_title="JudgeGate · 回归工作台", layout="wide")
demo_value = os.environ.get("JUDGEGATE_DEMO") or os.environ.get("JUDGEGATE_DEMO_EXPORT")
if demo_value:
    render_demo(Path(demo_value).expanduser().resolve())
    st.stop()

st.title("JudgeGate · 回归工作台")

workspace_value = os.environ.get("JUDGEGATE_WORKSPACE")
if not workspace_value:
    st.error("请设置 JUDGEGATE_WORKSPACE 指向外部工作区。")
    st.stop()

workspace = Path(workspace_value).expanduser().resolve()
data_root = dev_data(workspace)
database_path = workspace / "db" / "judgegate.sqlite"
if not database_path.is_file():
    st.error(f"运行数据库不存在：{database_path}")
    st.stop()

split_name = st.sidebar.selectbox("数据划分", ["Dev", "Frozen Test"])
is_dev = split_name == "Dev"
try:
    with open_database(database_path, readonly=True) as db:
        runs = complete_runs(db, data_root, split="dev" if is_dev else "frozen_test", include_web_single=is_dev)
except (OSError, sqlite3.Error, ValueError) as error:
    st.error(f"读取 {split_name} 运行失败：{error}")
    st.stop()

if not runs:
    st.info(f"没有已完成且结果齐全的 {split_name} 批次。")
    st.stop()

run_by_id = {run["run_id"]: run for run in runs}
run_ids = list(run_by_id)
default_old = V3_RUN if V3_RUN in run_by_id else run_ids[-1]
default_new = STRICT_RUN if STRICT_RUN in run_by_id else run_ids[0]
open_comparison = st.session_state.pop("open_comparison", None)
if open_comparison:
    st.session_state["old_run"], st.session_state["new_run"] = open_comparison
for key, default in (("old_run", default_old), ("new_run", default_new)):
    if st.session_state.get(key) not in run_by_id:
        st.session_state[key] = default

st.sidebar.caption(f"{split_name} 运行对比" if is_dev else "Frozen Test · 只读")
old_id = st.sidebar.selectbox(
    "回归基线", run_ids, key="old_run",
    format_func=lambda run_id: f"{run_id} · {run_description(run_id, run_by_id[run_id]['snapshot'])}",
)
new_id = st.sidebar.selectbox(
    "候选版本", run_ids, key="new_run",
    format_func=lambda run_id: f"{run_id} · {run_description(run_id, run_by_id[run_id]['snapshot'])}",
)
old_run, new_run = run_by_id[old_id], run_by_id[new_id]
try:
    old_rows, new_rows = comparison_scope(old_run["snapshot"], old_run["rows"], new_run["snapshot"], new_run["rows"])
except ValueError as error:
    st.error(str(error))
    st.stop()
comparison = compare_predictions(old_rows, new_rows)
counts = comparison["counts"]

tabs = ["实验总览", "版本回归", "证据回放", "工程成本"]
if is_dev:
    tabs.append("实验运行")
overview_tab, regression_tab, evidence_tab, cost_tab, *job_tabs = st.tabs(tabs)

if any(row["missing_reason"] == "missing_external_label_file" for row in new_rows):
    st.warning("未计分 · " + LABEL_MISSING_REASONS["missing_external_label_file"])

with overview_tab:
    st.subheader(f"完整 {split_name} 批次")
    full_runs = [run for run in runs if run["full"]]
    st.caption(f"加载 {len(full_runs)} 组完整批次。")
    summary_rows = []
    for run in full_runs:
        snapshot = run["snapshot"]
        metrics = binary_metrics(run["rows"])
        summary_rows.append({
            "Run ID": run["run_id"], "版本": run_description(run["run_id"], snapshot),
            "实验臂": snapshot.get("arm"), "部署": snapshot["deployment"],
            "样本": metrics["total"], "可评分": metrics["scored"], "Accuracy": percent(metrics["accuracy"]),
            "Precision": percent(metrics["precision"] if metrics["scored"] else None),
            "PASS Recall": percent(metrics["recall"] if metrics["scored"] else None),
            "F1": percent(metrics["f1"] if metrics["scored"] else None), "False PASS": metrics["fp"],
            "False FAIL": metrics["fn"], "FAIL Recall": percent(metrics["fail_recall"] if metrics["scored"] else None),
            "TP": metrics["tp"], "TN": metrics["tn"], "FP": metrics["fp"], "FN": metrics["fn"],
        })
    st.dataframe(summary_rows, width="stretch", hide_index=True)

    st.subheader("所选版本混淆矩阵")
    matrix_metrics = binary_metrics(new_rows)
    if matrix_metrics["scored"]:
        st.dataframe([
            {"真实标签": "PASS / 1", "预测 PASS": matrix_metrics["tp"], "预测 FAIL": matrix_metrics["fn"]},
            {"真实标签": "FAIL / 0", "预测 PASS": matrix_metrics["fp"], "预测 FAIL": matrix_metrics["tn"]},
        ], width="content", hide_index=True)
    else:
        st.info("没有可评分的预测。")

with regression_tab:
    st.subheader("回归账本")
    st.caption(f"有效配对 {counts['comparable']} · 新版严格成功 {counts['strict_new_success']}/{len(new_rows)}")
    if old_run["snapshot"]["index_sha256"] != new_run["snapshot"]["index_sha256"]:
        st.warning("两版的输入摘要不同，请核对数据版本。")
    with st.expander("运行配置与耗时"):
        settings = []
        for run, rows in ((old_run, old_rows), (new_run, new_rows)):
            snapshot = run["snapshot"]
            elapsed = datetime.fromisoformat(run["finished_at"]) - datetime.fromisoformat(snapshot["started_at"])
            settings.append({
                "Run ID": run["run_id"], "版本": run_description(run["run_id"], snapshot),
                "部署": snapshot["deployment"], "输入 SHA-256": snapshot["index_sha256"],
                "对比条数": len(rows), "运行跨度": seconds(elapsed.total_seconds()),
                "图像长边": snapshot["image_max_edge"], "工具": json.dumps(snapshot.get("tools"), ensure_ascii=False),
            })
        st.dataframe(settings, width="stretch", hide_index=True)
    metric_columns = st.columns(5)
    metric_columns[0].metric("救回总数", counts["rescued"])
    metric_columns[1].metric("改坏总数", counts["damaged"])
    metric_columns[2].metric("净收益", counts["net_gain"])
    metric_columns[3].metric("共同正确", counts.get("shared_correct", 0))
    metric_columns[4].metric("共同错误", counts.get("shared_error", 0))
    st.dataframe([
        {"变化类型": label, "数量": counts[key]} for key, label in REGRESSION_CHANGES.items()
    ], width="content", hide_index=True)

    categories = sorted({item["category"] for item in comparison["details"]})
    selected_categories = st.multiselect(
        "账本筛选", categories, default=categories, format_func=category_label,
        key=f"categories_{'dev' if is_dev else 'frozen_test'}_{old_id}_{new_id}",
    )
    visible_items = [item for item in comparison["details"] if item["category"] in selected_categories]
    st.dataframe([
        {
            "sample_id": item["sample_id"], "官方标签": item.get("label"),
            "肯定票 / 总票": vote_summary(item.get("new") or item.get("old")),
            "旧预测": prediction(item.get("old")), "新预测": prediction(item.get("new")),
            "分类": REGRESSION_CHANGES.get(item["category"], item["category"]),
            "未计分原因": LABEL_MISSING_REASONS.get((item["new"] or item["old"])["missing_reason"], ""),
        }
        for item in visible_items
    ], width="stretch", hide_index=True)

with evidence_tab:
    st.subheader("单条证据回放")
    evidence_ids = [row["sample_id"] for row in new_rows if row.get("sample") is not None]
    selected_id = st.selectbox(
        f"{split_name} 图对", evidence_ids,
        key=f"evidence_{'dev' if is_dev else 'frozen_test'}_{old_id}_{new_id}",
    )
    before = next((row for row in old_rows if row["sample_id"] == selected_id), None)
    after = next((row for row in new_rows if row["sample_id"] == selected_id), None)
    selected_row = after or before
    sample = selected_row.get("sample")
    label = selected_row["label"]
    if label is None:
        st.caption("未计分 · " + LABEL_MISSING_REASONS[selected_row["missing_reason"]])
    else:
        st.caption(f"标签 {label} · 肯定票 {vote_summary(selected_row)}")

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
            st.markdown(f"**{run_description(run_id, run_by_id[run_id]['snapshot'])}**")
            if detail is None:
                st.warning("该运行没有这条样本结果。")
                continue
            st.write(f"判决 {prediction(detail)} · 工具 {detail.get('actual_arm')}")
            st.write(detail.get("evidence") or "无模型判决理由")
            if detail["status"] == "ERROR":
                result = detail["result"]
                attempts = result.get("attempts") or []
                reason = result.get("error") or (attempts[-1].get("error") if attempts else None)
                if reason:
                    st.warning(reason)
            request = detail.get("request") or {}
            if request.get("reused_from_run_id"):
                st.caption(f"复用判决来源 · {request['reused_from_run_id']}")
            tool_data = request.get("tools") or {}
            if tool_data.get("degradation"):
                st.warning(tool_data["degradation"]["reason"])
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
            "Run ID": run["run_id"], "版本": run_description(run["run_id"], run["snapshot"]),
            "实际请求": cost["requests"], "重试": cost["retries"],
            "复用成功结果": cost["reused"],
            "Token": number(cost["tokens"]),
            "裁判缓存命中": f"{cost['judge_cache_hits']}/{cost['judge_cache_lookups']} ({percent(cost['judge_cache_rate'])})" if cost["judge_cache_lookups"] else "N/A",
            "视觉工具缓存命中": f"{cost['tool_cache_hits']}/{cost['tool_cache_lookups']} ({percent(cost['tool_cache_rate'])})" if cost["tool_cache_lookups"] else "N/A",
            "VLM 延迟合计": seconds(cost["latency_total_seconds"]),
            "VLM 平均尝试延迟": seconds(cost["latency_mean_seconds"]),
        })
    st.dataframe(cost_rows, width="stretch", hide_index=True)
    st.caption("请求、Token 和延迟仅计入本次实际发出的 VLM 尝试。缓存复用不重复计费。延迟为记录的单次 VLM 尝试耗时，不含本地工具处理。")

if job_tabs:
    with job_tabs[0]:
        rerun_form(workspace, run_by_id)
        job_progress(workspace, database_path)
