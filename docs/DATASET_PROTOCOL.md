# 数据协议

Day 0 从 [Subjects2k 数据卡](https://huggingface.co/datasets/chaenayo/Subjects2k/blob/22d6445550c1b4418110f1bd0f277d75ac1b4bd6/README.md) 对应的版本读取数据。来源 split 为 `test`，本项目看过的样本进入 `dev`。固定版本写入数据清单和导入脚本。

- `indexes/inputs.jsonl` 保存图对 ID、项目划分、两张 PNG 的相对路径与文件 SHA-256。路径以外部数据集目录 `datasets/subjects2k/` 为基准，图像在 `media/` 中。
- `indexes/labels_external.jsonl` 保存官方判断、投票、票数和肯定票比例。只有预测落盘后才读取这个索引并按 `sample_id` 对齐。
- `manifests/issues.jsonl` 记录跳过的坏图、缺字段、重复 ID 和标签冲突。`manifests/manifest.json` 保存来源信息和导入数量。

检查 `human_agreement` 是否等于肯定票比例，并用整数比较验证官方 80% 门槛。原始 `gpt_score` 仅列在来源字段清单中。图片与运行记录存放在代码仓库之外。
