"""Read-only Streamlit workbench for saved Dev predictions and evidence."""

import os
from pathlib import Path

import streamlit as st

from judgegate.metrics.evaluation import binary_metrics, compare_predictions
from judgegate.metrics.runs import run_rows
from judgegate.storage.repository import open_database


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def prediction(row):
    if row is None or row.get("prediction") is None:
        return "ERROR / 无结果"
    return "PASS" if row["prediction"] else "FAIL"


def positive_votes(row):
    return sum(vote == 1 for vote in row.get("human_votes") or [])


def vote_count(row):
    return row.get("num_human_votes") or len(row.get("human_votes") or [])


def vote_summary(row):
    if row is None or row.get("human_votes") is None:
        return "—"
    return f"{positive_votes(row)} / {vote_count(row)}"


st.set_page_config(page_title="JudgeGate · Dev 回归工作台", layout="wide")
st.title("JudgeGate · Dev 回归工作台")

workspace_value = os.environ.get("JUDGEGATE_WORKSPACE")
if not workspace_value:
    st.error("请设置 JUDGEGATE_WORKSPACE 指向 JudgeGate-day0 工作区。")
    st.stop()
workspace = Path(workspace_value).expanduser().resolve()
data_root = workspace / "datasets" / "subjects2k" / "week1"
database_path = workspace / "db" / "judgegate.sqlite"

try:
    with open_database(database_path) as db:
        runs = db.execute(
            "SELECT run_id, snapshot, finished_at FROM runs ORDER BY run_id DESC"
        ).fetchall()
        if not runs:
            st.info("数据库中没有已保存的运行。")
            st.stop()
        snapshots = {row["run_id"]: row["snapshot"] for row in runs}
        run_ids = [row["run_id"] for row in runs]
        st.sidebar.caption("历史 Dev 推理和公开标签只读展示")
        old_id = st.sidebar.selectbox("基线运行", run_ids, index=min(2, len(run_ids) - 1))
        new_id = st.sidebar.selectbox("对比运行", run_ids, index=0)
        old_snapshot, old_rows = run_rows(db, old_id, data_root)
        new_snapshot, new_rows = run_rows(db, new_id, data_root)
except (OSError, ValueError) as error:
    st.error(f"读取运行失败：{error}")
    st.stop()

old_metrics = binary_metrics(old_rows)
new_metrics = binary_metrics(new_rows)
left, right = st.columns(2)
for column, run_id, snapshot, metrics in (
    (left, old_id, old_snapshot, old_metrics),
    (right, new_id, new_snapshot, new_metrics),
):
    with column:
        st.subheader(run_id)
        st.caption(f"{snapshot.get('arm')} · {snapshot.get('model')} · {len(snapshot.get('sample_ids', []))} 条")
        st.caption(f"配置：{snapshot.get('tools') or '无视觉工具'} · image_max_edge={snapshot.get('image_max_edge')}")
        st.write(f"Accuracy {percent(metrics['accuracy'])} · Precision {percent(metrics['precision'])} · PASS Recall {percent(metrics['recall'])} · FAIL Recall {percent(metrics['fail_recall'])} · F1 {percent(metrics['f1'])}")
        st.write(f"可评分 {metrics['scored']} / {metrics['total']} · 标签正 {metrics['positive_labels']} · 标签负 {metrics['negative_labels']} · ERROR {metrics['prediction_errors']} · 降级 {metrics['degraded']}")
        st.write(f"TP {metrics['tp']} · TN {metrics['tn']} · FP {metrics['fp']} · FN {metrics['fn']}")

comparison = compare_predictions(old_rows, new_rows)
counts = comparison["counts"]
st.subheader("回归账本")
rescued = counts.get("rescued_miss", 0) + counts.get("rescued_false_reject", 0)
damaged = counts.get("new_false_reject", 0) + counts.get("new_miss", 0)
st.write(f"可比较 {counts['comparable']} · 救回 {rescued}（漏放 {counts.get('rescued_miss', 0)}，误拦 {counts.get('rescued_false_reject', 0)}）· 改坏 {damaged}（新增误拦 {counts.get('new_false_reject', 0)}，新增漏放 {counts.get('new_miss', 0)}）· 共同错误 {counts.get('shared_error', 0)} · 共同正确 {counts.get('shared_correct', 0)} · 净变化 {counts['net_gain']}")
categories = sorted({item["category"] for item in comparison["details"]})
selected = st.multiselect("按账本类别筛选", categories, default=categories)
visible = [item for item in comparison["details"] if item["category"] in selected]
st.dataframe([
    {
        "sample_id": item["sample_id"], "官方标签": item.get("label"),
        "肯定票 / 总票": vote_summary(item.get("new") or item.get("old")),
        "旧预测": prediction(item.get("old")), "新预测": prediction(item.get("new")),
        "分类": item["category"],
        "旧工具状态": item.get("old", {}).get("actual_arm") if item.get("old") else None,
        "新工具状态": item.get("new", {}).get("actual_arm") if item.get("new") else None,
    }
    for item in visible
], width="stretch", hide_index=True)

sample_options = [item["sample_id"] for item in visible]
if sample_options:
    sample_id = st.selectbox("查看单条证据", sample_options)
    selected_item = next(item for item in visible if item["sample_id"] == sample_id)
    old_row, new_row = selected_item.get("old"), selected_item.get("new")
    row = new_row or old_row
    sample = row.get("sample") if row else None
    if sample is None:
        st.warning("该运行条目无法匹配 Dev 输入索引。")
    else:
        st.markdown(f"**公开标签** {row.get('label') if row.get('label') is not None else '未计分'} · 肯定票 {positive_votes(row)} / {vote_count(row)} · {selected_item['category']}")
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
        for title, detail in ((old_id, old_row), (new_id, new_row)):
            if detail is None:
                continue
            with st.expander(f"{title} 的裁判证据", expanded=(title == new_id)):
                st.write(f"预测 {prediction(detail)} · 实际工具 {detail.get('actual_arm')} · 缓存命中 {detail.get('cache_hit')} · 请求数 {detail.get('request_count')}")
                st.write(detail.get("evidence") or "无模型文本证据")
                request = detail.get("request") or {}
                if request.get("prompt"):
                    st.code(request["prompt"], language=None)
                tool_rows = (request.get("tools") or {})
                for role in ("reference", "test"):
                    tool = tool_rows.get(role)
                    if not tool or not tool.get("path"):
                        continue
                    overlay_path = (workspace / "artifacts" / tool["path"] / "overlay.png").resolve()
                    if overlay_path.is_relative_to((workspace / "artifacts").resolve()) and overlay_path.is_file():
                        st.image(str(overlay_path), caption=f"{role} Mask / BBox", width=360)
                crop = tool_rows.get("crop")
                if crop and crop.get("path"):
                    crop_path = (workspace / "artifacts" / crop["path"]).resolve()
                    if crop_path.is_relative_to((workspace / "artifacts").resolve()) and crop_path.is_file():
                        st.image(str(crop_path), caption="主体裁图对", width=600)
                if tool_rows.get("degradation"):
                    st.warning(f"工具降级：{tool_rows['degradation'].get('reason')}")
else:
    st.info("当前筛选没有匹配样本。")
