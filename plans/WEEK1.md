# 第一周 · 从一对图片跑到可恢复的批处理

[总计划](../PLAN.md) · [Day 0](WEEK0_DAY0.md) · [数据协议](../docs/DATASET_PROTOCOL.md) · [评测协议](../docs/EVALUATION_PROTOCOL.md) · [第二周](WEEK2.md)

本周 15–20 小时，包含 Day 0。所有代码和测试都在服务器现有虚拟环境里完成。优先做到输入一条样本，终端能打印判断、证据和运行 ID，再扩展到批处理。

## 1. 把一个真实请求变成可测试的函数，约 3 小时

- [ ] 在服务器仓库创建 `src/judgegate/`、`configs/`、`scripts/`、`tests/`。记录直接依赖及已验证版本。沿用 Day 0 通过的服务配置与图片布局。
- [ ] `schemas.py` 定义 `EvalSample`、`ToolEvidence`、`JudgeResult`、`RunMeta`。`datasets/` 校验图片和哈希，推理函数只接收待判信息。`media/` 做方向校正、保比例缩放和角色标记。
- [ ] `llm/` 封装 `judge(sample, evidence, config)`。分开处理网络超时、非成功响应、截断和无效 JSON。对临时请求故障做有上限的重试，记录每次尝试，格式错误留下原文和校验错误。
- [ ] 模型返回 `identity_preserved` 和 `evidence`，校验枚举值和证据是否完整。非法输出记 ERROR，保留原文。先跑通 `v1_direct`。

## 2. 从单条运行扩展到批次，约 3 小时

- [ ] 扩展 `prepare_data.py`，按需导入 20–50 对 Subjects2k。按图对 ID 与图像哈希分组，分别写出 Dev 和留出集的输入与只读标签索引。核对重复、解码失败和标签缺失数量。在 Dev 上完成调试。
- [ ] `pipeline/` 下实现 SQLite 表 `runs`、`run_results`、`step_cache`。逐条提交事务，保存运行配置快照、裁判输出和错误。大图存文件，数据库存相对路径及哈希。
- [ ] 编写 `scripts/run_batch.py`，支持 `--split`、`--arm`、`--limit` 和 `--resume`。运行摘要打印 `run_id`、已完成条数、错误条数、降级条数和耗时。
- [ ] 手动在两条之间终止一次，再续跑。核对同一批次没有重复结果，已完成样本不再次调用服务。用测试替身模拟一次图片解码失败，确认只影响对应记录。

## 3. 接入主体裁图和相似度，约 4–5 小时

- [ ] `tools/fg_segment.py` 先用 CPU 跑一张，保存参考图和测试图的 mask、bbox 与面积。核实前景极性、坐标映射和缩放后边界。
- [ ] `tools/subject_crop.py` 在原彩图上外扩裁切，保留边缘，拼图标出参考图和测试图。拿一组靠边主体检查越界问题。跑通 `v3_crop_only`。
- [ ] `tools/dino_metric.py` 固定权重、特征层、缩放和归一化方式。用同图对照检查计算，保存 `cosine_raw`、`cosine_masked` 和差值。将数值仅用作身份判断提示，跑通 `v4_crop_metric`。
- [ ] 用空 mask、多个主体、权重不可用的测试输入验证回退。查看实际发送了哪些图片和证据，确认未产生虚假的相似度。工具不可用时仍能查看 V1/V3 的既有结果。

## 4. 验证缓存和测试，约 3–5 小时

实现[三级缓存规则](../docs/EVALUATION_PROTOCOL.md)。先用可计数的模拟客户端写断言，再用一小批真实 Dev 图核查日志。

| 操作 | 应观察到的结果 |
|---|---|
| 相同配置再跑一次 | 新运行有独立记录，成功项复用缓存，真实调用数为零 |
| 只改身份判断规则或注入提示的阈值 | 复用工具证据，重发受影响的裁判请求 |
| 修改裁图边距 | 分割仍命中，受影响裁图和依赖它的步骤重算 |
| 交换图片顺序 | 请求缓存失效，角色标记同步调整 |
| 禁用客户端请求后查看旧结果 | 能读取数据库和原有证据文件 |

- [ ] `tests/unit/` 覆盖字段映射、错误解析、缓存键、跨集重复和标签隔离。用同一图对有无标签索引两种情况验证模型请求与缓存键相同。`tests/integration/` 用临时库验证续跑和产物路径。`tests/e2e/` 通过显式开关访问服务器模型。

## 本周演示

以下为拟实现的服务器 CLI。先用小批量排错，正式比较时确保各版本使用完全相同的样本清单。

```bash
python scripts/run_batch.py --split dev --arm v1_direct --limit 4
python scripts/run_batch.py --split dev --arm v3_crop_only --limit 4
python scripts/run_batch.py --split dev --arm v4_crop_metric --limit 4
```

验收时选定一个 `sample_id`，沿着运行记录找到图片、模型输入、响应、错误处理和缓存命中。能说明一个请求为什么被复用，以及下一次为什么要重算。尚未接通的模型或工具明确列为待办。
