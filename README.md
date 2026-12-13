# JudgeGate

JudgeGate 计划用 Subjects2k 公开图对评测主体身份判断，并在工作台中回放证据、比较两次运行的误判。

- [总计划](PLAN.md)记录三周目标和交付内容。
- [Day 0 计划](plans/WEEK0_DAY0.md)记录如何用第一对公开图片验证服务器。
- [Day 0 报告](docs/DAY0_REPORT.md)记录真实视觉请求和标签对齐结果。[服务器说明](docs/SERVER_SETUP.md)提供复现命令。
- [目录结构说明](docs/目录结构.md)记录服务器文件布局和 Python 项目结构。

Python 源码放在 `src/judgegate/`，执行入口放在 `scripts/`。实验配置与提示词分别放在 `configs/` 和 `prompts/`，测试放在 `tests/`，探索笔记放在 `notebooks/`。

开发沿用已有 `.venv`。本机外部工作区为 `~/projects/JudgeGate-day0/`，存放图像、索引和实验产物。可通过 `.env.example` 中的 `JUDGEGATE_WORKSPACE` 配置工作区路径。模型继续使用现有 Hugging Face 缓存。

## Week 1 单条 Dev 判断

在已导入 Day 0 样本且本机视觉服务可用时运行

```bash
PYTHONPATH=src .venv/bin/python -m judgegate \
  --workspace "$HOME/projects/JudgeGate-day0" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.8-27B-FP8 \
  --sample-id subjects2k_000028
```

终端显示运行 ID、判决和证据。请求摘要、响应和每次尝试保存在外部工作区的 `runs/<run_id>/`。

## Week 1 批处理

首次导入使用[数据协议](docs/DATASET_PROTOCOL.md)中的 20 对 Dev 和 10 对 Frozen Test 配置。Dev 支持整图、整图加裁图、整图加裁图与相似度三种配置。视觉工具环境见[服务器说明](docs/SERVER_SETUP.md)。

```bash
export JUDGEGATE_WORKSPACE="$HOME/projects/JudgeGate-day0"
export VLLM_BASE_URL=http://127.0.0.1:8000/v1
export VLLM_MODEL=Qwen/Qwen3.8-27B-FP8

PYTHONPATH=src .venv/bin/python scripts/run_batch.py --split dev --arm v1_direct --limit 2
PYTHONPATH=src .venv/bin/python scripts/run_batch.py --resume RUN_ID
```

批次快照、每条结果和裁判缓存保存在外部工作区的 `db/judgegate.sqlite`。续跑读取原运行配置，跳过已落库的记录。重复运行相同请求时会建立新运行并复用已缓存的成功结果。模型部署发生变化时用 `--deployment` 指定新的部署标识。

三个版本使用同一份 Dev 输入索引。Week 1 使用下面的命令跑满 20 对。

```bash
for arm in v1_direct v3_crop_only v4_crop_metric; do
  PYTHONPATH=src .venv/bin/python scripts/run_batch.py --split dev --arm "$arm" --limit 20
done
```

Mask、叠加图、裁图和 DINOv2 数值保存在外部工作区的 `artifacts/`。按运行 ID 与样本 ID 可在 SQLite 中复查判决、证据、降级原因和实际发送的图片布局。

## Week 2 工作台

工作台支持历史 Dev 评测、单条证据回放和后台 Dev 重跑。启动命令、四组真实结果、测试方式和第三周拟冻结配置见 [Week 2 交付与验收](docs/WEEK2_REPORT.md)。
