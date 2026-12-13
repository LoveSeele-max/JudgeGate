# Day 0 · 用第一对公开图片验证服务器

[总计划](../PLAN.md) · [服务器说明](../docs/SERVER_SETUP.md) · [数据协议](../docs/DATASET_PROTOCOL.md) · [第一周](WEEK1.md)

预计 2–3 小时，计入第一周。今天的产物是一条能从公开图对追溯到模型预测和官方判断的记录。所有脚本都在服务器上编写和运行。

## 1. 复用已有环境，约 15 分钟

- [ ] Remote SSH 打开项目目录，激活现有环境。确认 Python 路径、可写数据盘、Hugging Face 缓存和运行目录。按服务器说明核实实际模型 ID，保留原 Docker 服务。
- [ ] 配置忽略规则，排除凭据、原始图片、权重、数据库和日志。核对读取数据所需的 `datasets`、Pillow 和 HTTP 客户端。

## 2. 读取几对 Subjects2k，约 45 分钟

先在服务器小批读取，检查实际字段和图片解码。以下是探测示例，正式导入时记录并固定数据版本。

```python
from itertools import islice
from datasets import load_dataset

rows = load_dataset('chaenayo/Subjects2k', split='test', streaming=True)
for row in islice(rows, 3):
    print(row['pair_id'], row['reference_image'].size, row['test_image'].size)
    print(row['binary_label'], row['num_human_votes'], row['human_agreement'])
```

- [ ] 在 `scripts/prepare_data.py` 实现小批量导入，按[数据协议](../docs/DATASET_PROTOCOL.md)分开输出 `inputs.jsonl` 与 `labels_external.jsonl`，记录来源 ID、字段和图片摘要。已查看的样本归 Dev。
- [ ] 按原始投票规则自动校验。缺图、坏图或标签冲突记录在异常清单里。若网络暂不可用，可读同一来源的已缓存快照；没有缓存时先做接口响应解析测试，保留数据接入待办。

## 3. 验证视觉请求，约 45–60 分钟

在 `scripts/day0_vllm_probe.py` 里只读输入索引。通过当前 Chat Completions 端点传图片，用与实际编码匹配的 `image_url` data URL。以下测试都取材于已导入的公开 Dev 图。

| 测试 | 请求 | 通过条件 |
|---|---|---|
| 单图 | 请描述显著外观 | 返回可在图上核对的内容 |
| 双图角色 | 选两张差异明显的公开图，按顺序描述，然后交换顺序 | 角色随输入顺序变化，结果只用于接口检查 |
| 真实图对 | 同一条记录的参考图和测试图，判断主体是否仍是同一个 | 返回 `identity_preserved` 与 `evidence`，能通过结构校验 |
| 多图布局 | 在同一图对上附加由原图导出的裁图拼图 | 记录实际可用的图片数量和布局，失败时参考服务器说明 |

- [ ] 保存脱敏请求摘要、图像哈希、服务 ID、响应、耗时和用量。检查实际发送内容中不含投票、公开标签、原数据评分或含答案的文件名。
- [ ] 预测保存后才连接外部标签，打印 `sample_id`、官方值、预测和是否一致。预测与标签不一致也可以通过接口验收。

## 4. 留下开工记录，约 15 分钟

在 `docs/DAY0_REPORT.md` 记录读到的图对数、数据版本、解释器、图片布局、首次有效预测、标签匹配结果和未解决的问题。若视觉服务受限，先用固定响应测试解析、缓存和页面，真实模型验收保持待完成。
