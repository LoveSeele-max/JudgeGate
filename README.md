# JudgeGate

JudgeGate 是一个多模态评测工作台，用公开人工标签评估模型能否判断两张图中是否为**同一个具体主体**，并回放误判、比较版本和核算真实请求成本。

## 项目解决的问题

两张图里的车可以是同款，花盆里的植物也可能长得很像。JudgeGate 要判断的是参考图中的具体主体是否保留。类别相似、编辑指令遵循和整体图像质量属于独立的评估维度。工作台把每次判决与整图、前景证据和模型理由关联起来，便于追踪漏放和误拦。

## 核心结果

实验覆盖 **30 对 Subjects2k 自选样本**，其中 Dev 20 对、Frozen Test 10 对。主模型为 `Qwen/Qwen3.8-27B-FP8`。

| 实验 | 实际结果 |
| --- | --- |
| Dev · 整图 → 整图加裁图 | V1 **10/20** → V3 **12/20**，救回 3 条、改坏 1 条，净收益 **+2** |
| Dev · 在裁图上追加相似度 | V4 **10/20**，相对于 V3 改坏 2 条 |
| Frozen Test · 正式留出评测 | V1、V3、V4 均为 **9/10**，10 条判决逐条一致 |
| Dev · V3 同配置缓存重跑 | 批次 **101.161 → 3.870 秒**，加速 **26.14 倍**，实际模型请求 **20 → 0 次** |

质量指标对应各自的固定子集。性能数字衡量批次缓存复用带来的端到端收益。[最终评测报告](EVAL_REPORT.md)

## 架构与实验版本

```mermaid
flowchart LR
    I[公开图对与输入索引] --> P[批处理流水线]
    P --> T[RMBG 裁图与 DINOv2 证据]
    P --> V[多模态裁判]
    T --> V
    V --> S[SQLite 预测 快照 请求与裁判缓存]
    T --> A[外部视觉证据与工具缓存]
    L[独立公开标签索引] --> M[按样本 ID 计分与回归]
    S --> M
    M --> W[CLI 对比与 Streamlit 工作台]
    A --> W
```

| 版本 | 模型收到的输入 |
| --- | --- |
| `v1_direct` | 参考图、测试图 |
| `v3_crop_only` | 两张整图，加 RMBG 前景裁图 |
| `v4_crop_metric` | V3 的图片，加 DINOv2 灰底前景余弦相似度 |

输入索引和公开标签分开保存，预测落库后按 `sample_id` 对齐。拆分按图对 ID 和图片 SHA-256 分组，Dev 与 Frozen Test 的图片哈希无交叉。工作台按运行快照展示同一划分的回归账本，记录救回、改坏、共同正确、共同错误和单边无有效输出。

分割缓存依赖原图、权重和阈值，裁图缓存依赖分割和外扩参数，裁判缓存依赖端点、模型部署与完整请求。仅改 Prompt 时可复用视觉证据。中断后按原运行 ID 续跑，跳过已落库样本。缓存响应的历史 Token 与请求耗时保留作证据，本轮成本仅累计实际请求。[数据协议](docs/DATASET_PROTOCOL.md) · [评测协议](docs/EVALUATION_PROTOCOL.md)

## 快速开始

从仓库根目录执行。以下命令使用 Linux 和 Python 3.11。已有历史工作区时，可直接设置路径并启动工作台。

### 无 GPU 演示回放

仓库提供一份脱敏的真实历史结果导出 `demo/judgegate_demo.json`。它只包含运行快照摘要、公开标签、预测、模型理由、请求参数和成本字段，不包含原图、裁图、Mask、权重、SQLite、服务器地址或本机路径。演示页面只读，不需要 GPU、vLLM、RMBG、DINOv2 或数据集下载。

演示只需要轻量依赖组。它不安装 PyTorch、Transformers、ONNX Runtime、Datasets 或任何模型权重。

```bash
python3.11 -m venv .venv-demo
.venv-demo/bin/python -m pip install -e '.[demo]'
```

```bash
export PYTHONPATH=src
export JUDGEGATE_DEMO="$PWD/demo/judgegate_demo.json"
.venv-demo/bin/streamlit run apps/workbench.py --server.address 127.0.0.1
```

页面标题会显示“历史实验回放 / DEMO”。可查看实验总览、回归账本、误判筛选、单条文本证据回放和工程成本。由于原图没有随仓库分发，演示证据页会明确显示图片不可用。需要图片回放时，使用下方的已有工作区历史回放。

演示验证范围为 Linux、Python 3.11。项目没有验证原生 Windows 兼容性。

### 完整真实模型评测安装

完整评测还需要数据集客户端、视觉工具依赖和外部权重。CPU 版 PyTorch 的安装方式和视觉工具的固定权重见[服务器说明](docs/SERVER_SETUP.md)。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[day0,vision,workbench]'
export JUDGEGATE_WORKSPACE="$HOME/judgegate-workspace"
```

### 下载数据和导入公开标签

以下命令用于尚未导入数据的工作区。先按固定 revision 导入 Day 0 的 3 对，再用其索引保留原有 Dev 样本并划分 20/10。导入脚本自动校验人工投票与 80% 门槛，输出输入索引、独立标签索引及摘要，目标目录需为新目录。

```bash
dataset="$JUDGEGATE_WORKSPACE/datasets/subjects2k"
.venv/bin/python scripts/prepare_data.py --output "$dataset" --limit 3
.venv/bin/python scripts/prepare_data.py --output "$dataset/week1" --limit 30 \
  --frozen-test-count 10 --dev-baseline "$dataset/indexes/inputs.jsonl"
```

### 接入模型并运行 Dev

准备可接收多图的 vLLM 兼容服务。下例的 URL 对应本机端点，按实际服务修改。需要鉴权时，从环境传入 `JUDGEGATE_API_KEY`。V3 需要 RMBG 权重，V4 还需要 DINOv2 权重。模型或部署变更时更新 `--deployment`，使裁判缓存按新部署区分。

```bash
export VLLM_BASE_URL=http://127.0.0.1:8000/v1
export VLLM_MODEL=Qwen/Qwen3.8-27B-FP8

for arm in v1_direct v3_crop_only v4_crop_metric; do
  .venv/bin/python scripts/run_batch.py --split dev --arm "$arm" \
    --deployment "$VLLM_MODEL" --prompt-file prompts/identity_v1.txt
done
```

先试小批量时可加 `--limit 2`。中断后使用 `scripts/run_batch.py --resume "$RUN_ID"`，其中 `RUN_ID` 来自原批次。对照时，将两次输出的运行 ID 分别存入 `OLD_RUN_ID` 和 `NEW_RUN_ID`，执行以下命令。正式 Frozen Test 的冻结配置、CLI 显式解锁命令和已完成的运行见[冻结前检查](docs/WEEK3_PREFLIGHT.md#下一阶段正式命令)及[正式评测记录](docs/WEEK3_FROZEN_RUN.md)。

```bash
.venv/bin/python scripts/compare_runs.py --old "$OLD_RUN_ID" --new "$NEW_RUN_ID"
```

### 启动 Streamlit 工作台

```bash
.venv/bin/streamlit run apps/workbench.py --server.address 127.0.0.1
```

连接已有数据库、输入图及工具产物即可回放，回放无需模型端点。Dev 支持编辑 Prompt 副本、提交单条或全量后台任务以及重试失败样本。Frozen Test 页面只读，展示已完成的正式运行和证据。[工作台使用与异常恢复](docs/WEEK2_REPORT.md)

### 已有工作区历史回放

正式数据库、图片和工具证据保存在仓库外。要查看完整原图与 Mask/BBox/裁图证据，设置自己的工作区路径后启动工作台。它不会复制数据到仓库。

```bash
unset JUDGEGATE_DEMO JUDGEGATE_DEMO_EXPORT
export JUDGEGATE_WORKSPACE="/path/to/judgegate-workspace"
.venv/bin/streamlit run apps/workbench.py --server.address 127.0.0.1
```

指定历史四组快照的回归测试需要额外设置 `JUDGEGATE_HISTORY_WORKSPACE`。没有该变量时，通用工作台测试仍会运行，固定历史快照测试会明确跳过。

### 运行自动化测试

```bash
.venv/bin/python -m unittest discover -s tests/unit
.venv/bin/python -m unittest discover -s tests/integration
```

集成套件包含 Streamlit AppTest、临时 SQLite、模拟 HTTP 服务和无 GPU 演示回放。固定历史快照测试需要设置 `JUDGEGATE_HISTORY_WORKSPACE`，缺少时会明确跳过。新环境不需要正式数据库即可运行通用测试和演示测试。

## 性能复核与报告

已有性能工作区可直接只读汇总。该路径由使用者指定，需包含 `runs.jsonl` 和 `db/judgegate.sqlite`，逐样本计时文件存在时一并汇总。

```bash
.venv/bin/python scripts/benchmark/summarize.py --workspace "$BENCHMARK_WORKSPACE"
```

从头采集 A/B/C/D 四组性能记录需显式指定一个尚不存在的独立目录和 Dev 来源工作区。以下命令会调用已配置的模型服务，适用于另行开展的 Dev 性能实验。

```bash
.venv/bin/python scripts/benchmark/run_experiments.py \
  --workspace "$BENCHMARK_WORKSPACE" --source-workspace "$JUDGEGATE_WORKSPACE"
```

[性能实验记录](docs/WEEK3_PERFORMANCE.md) · [最终评测报告](EVAL_REPORT.md)

## 仓库结构与复现边界

| 位置 | 用途 |
| --- | --- |
| `src/judgegate/` | 数据、视觉工具、模型调用、流水线、存储与评测 |
| `scripts/`、`scripts/benchmark/` | 数据导入、执行与对比、脱敏导出、Dev 性能采集与汇总 |
| `apps/workbench.py` | Streamlit 工作台 |
| `prompts/`、`tests/` | 版本化 Prompt、单元及集成测试 |
| `docs/`、`plans/` | 实验记录、协议与历史计划 |

数据来自 `chaenayo/Subjects2k` 的固定 revision `22d6445550c1b4418110f1bd0f277d75ac1b4bd6`。主裁判为 `Qwen/Qwen3.8-27B-FP8`，前景工具为 `briaai/RMBG-1.4` 与 `facebook/dinov2-small`。[数据来源与固定版本](docs/DATASET_PROTOCOL.md) · [权重来源与摘要](docs/SERVER_SETUP.md)

真实评测依赖外部图像数据、视觉工具权重和可用的多图模型端点。工作区数据库和证据文件独立于 Git 仓库。当前结果来自小样本，性能为共享服务上的单次顺序测量。跨批次实际请求可能得到不同判决，精确复现还取决于服务端部署和依赖环境。[稳定性观察](EVAL_REPORT.md#6-v3-跨批次稳定性观察)

Subjects2k 的 Hugging Face 数据卡标注为 MIT。`facebook/dinov2-small` 标注为 Apache-2.0。`briaai/RMBG-1.4` 使用 BRIA 自有模型许可，并注明 source-available、非商业使用条件。仓库因此只分发固定 revision、样本 ID、脱敏结果和按需获取说明，不分发第三方原图、视觉权重或原始运行数据库。使用前请按对应数据卡和模型许可核对用途。[Subjects2k 数据卡](https://huggingface.co/datasets/chaenayo/Subjects2k) · [RMBG-1.4 模型许可](https://bria.ai/bria-huggingface-model-license-agreement/) · [DINOv2 模型卡](https://huggingface.co/facebook/dinov2-small)
