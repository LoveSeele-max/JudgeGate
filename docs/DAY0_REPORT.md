# Day 0 验证摘要

2026-12-13 · Python 3.11.15 · `Qwen/Qwen3.8-27B-FP8`

- 导入 3 对 Subjects2k Dev 样本，六张图片均可解码，官方投票规则校验通过，导入异常为 0。[数据快照](DATASET_SNAPSHOT.md)记录来源版本、样本 ID 和图片哈希。
- 五次真实请求全部成功，覆盖单图、双图、双图换序、双图身份判决和附加裁图拼图。双图换序后，主体描述随顺序交换。已验证的请求布局为 1、2 和 3 张图。
- `subjects2k_000028` 的首条预测 `identity_preserved: true` 通过结构校验，落盘后与官方标签 `1` 对齐一致。本次只验证一条身份判决。

完整报告、响应和预览分别位于外部工作区的 `day0/reports/`、`day0/probes/probe-01/` 和 `day0/previews/probe-01/`。[服务器说明](SERVER_SETUP.md)记录复现命令。
