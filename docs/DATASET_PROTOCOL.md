# 数据协议

Day 0 从 [Subjects2k 数据卡](https://huggingface.co/datasets/chaenayo/Subjects2k/blob/22d6445550c1b4418110f1bd0f277d75ac1b4bd6/README.md) 对应的版本读取数据。来源 split 为 `test`，本项目看过的样本进入 `dev`。固定版本写入数据清单和导入脚本。

- `indexes/inputs.jsonl` 保存图对 ID、项目划分、两张 PNG 的相对路径与文件 SHA-256。路径以外部数据集目录 `datasets/subjects2k/` 为基准，图像在 `media/` 中。
- `indexes/labels_external.jsonl` 保存官方判断、投票、票数和肯定票比例。只有预测落盘后才读取这个索引并按 `sample_id` 对齐。
- `manifests/issues.jsonl` 记录跳过的坏图、缺字段、重复 ID 和标签冲突。`manifests/manifest.json` 保存来源信息和导入数量。

检查 `human_agreement` 是否等于肯定票比例，并用整数比较验证官方 80% 门槛。原始 `gpt_score` 仅列在来源字段清单中。图片与运行记录存放在代码仓库之外。

## Week 1 首批数据

沿用 Day 0 的固定数据版本，从来源顺序选取 30 对完整样本。导入时按图对 ID 和图像 SHA-256 连接相关记录，整组进入同一划分。Day 0 已用的 3 对及其相连样本固定留在 Dev，Frozen Test 优先从后面的组分配。

| 划分 | 图对 | 图片文件 | 用途 |
| --- | ---: | ---: | --- |
| Dev | 20 | 40 | 开发调试、Prompt 优化、工具验证和工作台演示 |
| Frozen Test | 10 | 20 | 第三周正式版本回归评测 |
| 合计 | 30 | 60 | 首批项目数据 |

首批数据位于外部工作区的 `datasets/subjects2k/week1/`。其中 `indexes/dev/` 与 `indexes/frozen_test/` 各自保存输入和标签索引，`manifests/split_manifest.json` 记录归属与索引哈希。正式留出评测需要从 CLI 显式解锁，见 [Week 3 冻结前检查](WEEK3_PREFLIGHT.md)。

首次导入时从项目根目录执行

```bash
dataset="${JUDGEGATE_WORKSPACE:?Set JUDGEGATE_WORKSPACE}/datasets/subjects2k"
env -u ALL_PROXY -u all_proxy HF_ENDPOINT=https://huggingface.co \
  HF_HOME="$HOME/.cache/huggingface" PYTHONPATH=src \
  .venv/bin/python scripts/prepare_data.py --output "$dataset/week1" --limit 30 \
  --frozen-test-count 10 --dev-baseline "$dataset/indexes/inputs.jsonl"
```
