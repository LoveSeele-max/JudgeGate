# Week 3 冻结前检查

2026 年 12 月 14 日，服务器本地时区。**具备进入下一阶段正式留出评测的条件。** 现有 27B 端点健康，数据和工具摘要核对通过，正式入口已用模拟模型验证。本阶段结束时，真实 Frozen Test 裁判运行数仍为 **0**。

## 数据完整性

数据为 `chaenayo/Subjects2k`，源 split 为 `test`，固定 revision 为 `22d6445550c1b4418110f1bd0f277d75ac1b4bd6`。导入 manifest 记录请求和成功导入各 30 对，问题数为 0。原 3 条 Day 0 图对均留在 Dev。

| 项目划分 | 图对 | 可解码图片文件 | 唯一图片 SHA-256 | 输入与标签 ID |
| --- | ---: | ---: | ---: | --- |
| Dev | 20 | 40 | 40 | 各自唯一，逐条对应 |
| Frozen Test | 10 | 20 | 20 | 各自唯一，逐条对应 |

两组的样本 ID、图片路径、图片哈希交集均为 0。60 张图片逐文件读取字节、比对 SHA-256 并自动验证解码。输入顺序、归属、数量和四份索引的摘要与拆分 manifest 一致。标签仅做程序化的 ID、字段与投票阈值一致性检查。本记录只保留验证摘要。

| 文件 | SHA-256 |
| --- | --- |
| `manifests/manifest.json` | `9875c2911adbb72deb9c47c4db71373ac526b79c5fc5d39efe8394ce663b8ff2` |
| `manifests/split_manifest.json` | `07981b33a1be003b130a4cdfba8ecc19085900f71f87f3ac9b4e65fd80bb33a0` |
| Dev 输入索引 | `e4c2d38b4eae959ec30e3a3b3ae88ed1dcfbe22e24c790101c6ec3068bda572b` |
| Dev 标签索引 | `4af1a8870ff67ed47414baf9d8067d84e0b375e960f1487414a09a98e566d2cd` |
| Frozen Test 输入索引 | `d6eaeba99bf2ad3fe334ce8443204aa5cf21ef1b72a27761b96fc80ce5798725` |
| Frozen Test 标签索引 | `56c609e1e5dcf6fd1e32219827662f340754cff8940cdaa9a61788c7c209d672` |

正式 SQLite 以只读方式打开，记录 9 次 Dev 运行（含试跑）和 0 次 Frozen Test 运行。回归与隔离测试前后数据库 SHA-256 一致，为 `28940406afee45e834c92b56f2fe7ea659a7cd7917459a94f7fd1b64be72bfb6`。

## 正式评测入口

| 检查 | 结果 |
| --- | --- |
| 批处理与续跑 | CLI 显式使用 `--split frozen_test --unlock-frozen-test` 启动全量，续跑也需解锁。运行前核对输入 split 与顺序，续跑核对已保存的输入摘要。 |
| 隔离与计分 | 推理读取输入索引。完整批次结束后，计分按运行快照的 split 读取对应标签；缺标签时保留预测和证据。 |
| CLI 版本比较 | 使用 `--old` 和 `--new`。跨 split 比较被拒绝，Frozen Test 对照要求输入索引摘要一致。 |
| 工作台回放 | 侧栏切换 Frozen Test，只读展示完成且结果齐全的批次。网页提交、继续和失败重试仍限于 Dev。 |
| 历史记录与缓存 | 新运行分配新 ID，SQLite 行按运行 ID 与样本 ID 隔离。视觉产物按内容键复用。裁判缓存使用端点、模型部署、模型 ID、最终 Prompt、有序图片字节和请求参数；留出缓存与 Dev 分开，原 Dev 缓存键保持兼容。 |

## 拟冻结配置与来源

开始检查时本地与 GitHub `main` 均指向 `826e2d5f486115e7f9e4f081e4b5f58d3a006e0d`。仓库已有一份未跟踪的 Week 2 建议文档。本报告与评测入口由本次提交交付，正式执行时用 `git rev-parse HEAD` 记录所用提交。

四次历史快照未记录 Git commit 和 Python/包版本。Git 历史能对应到保存 Week 1 实现与验收记录的 `d51a10d`，以及保存严格 Prompt 实验的 `3941a8c`。历史进程实际检出的提交与软件版本无法从快照补证。当前服务器实测版本如下。

| 类别 | 版本 |
| --- | --- |
| Python / 客户端 | Python 3.11.15、httpx2 2.18.1、pydantic 2.14.4、Pillow 13.0.0 |
| 视觉工具 | NumPy 2.4.6、SciPy 1.17.1、ONNX Runtime 1.32.0、PyTorch 2.9.1+cpu、Transformers 5.19.0、safetensors 0.8.0 |
| 数据 / 工作台 | datasets 5.2.0、Streamlit 1.68.0、pandas 3.1.2 |

- 模型 ID 与部署标识均为 `Qwen/Qwen3.8-27B-FP8`。用于正式对照的三个 arm 沿用原版 `identity_v1`，以原版 V3 为主基线。Prompt 哈希按去除文件尾部换行后的快照文本计算。`identity_v1` 为 `8bf20de3e6bf159cadd25a03621015168a1a35c86bd86ade170486c8c90197e9`；Dev 负结果 `identity_v2_specific_subject` 为 `3a65b7581c670425288d440c7825f62879051efcefd5fe3e4895bdc2e611c87e`。现有文件与快照文本逐字一致。
- V1 发送 Reference、Test，V3/V4 再发送左参考、右测试的主体裁图。按 EXIF 方向转换为 RGB PNG，LANCZOS 长边限制 768 像素。核对了 80 条真实 Dev 请求摘要的顺序和参数。`temperature=0`、`max_tokens=768`、JSON 对象输出、`enable_thinking=false`。快照记录单次超时 90 秒和最多 3 次尝试，重试等待为 0.5 秒和 1.0 秒，适用于超时、网络错误和可重试 HTTP 状态。
- RMBG 1.4 在 CPU 上以 1024×1024 输入分割，阈值 0.5，BBox 外扩 0.1，沿用单主体检查。ONNX 权重 SHA-256 为 `8cafcf770b06757c4eaced21b1a88e57fd2b66de01b8045f35f01535ba742e0f`，与快照一致。
- V4 沿用 CPU DINOv2-small。预处理短边 256、中心裁剪 224、ImageNet 均值与标准差，取最后一层 CLS 向量计算余弦。灰底值 127，计算整图和去背景前景的相似度，请求中使用后者。配置与权重组合摘要为 `682a720424abdb471550461b8f45314fe6a97b8160bc6bdb27251ca9e85a8c4e`；权重文件 SHA-256 为 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`，组合摘要与快照一致。

## 回归验证

- 24 项单元测试、16 项集成测试全部通过，包含 Streamlit AppTest。独立临时工作区与 MockModel 验证了 CLI 解锁、续跑保护、全量限制、Dev/留出缓存隔离、同 split 计分、跨 split 拒绝、未结束结果不可读及工作台只读模式。
- 四组真实 Dev 只读复核与 [Week 2 交付](WEEK2_REPORT.md) 一致。V1、原版 V3、V4、严格 Prompt V3 正确数依次为 **10/20、12/20、10/20、10/20**。V1→V3、V3→V4、V3→严格 Prompt V3 的净收益分别为 **+2、−2、−2**。AppTest 核对了历史对照和原图、Mask/BBox、裁图组件。
- 在真实 Dev 的隔离副本执行完整 V3 CLI，使用原快照配置并阻断真实模型调用。裁判缓存 **20/20**、分割 **40/40**、裁图 **20/20** 命中，实际请求、错误和降级均为 **0**。新运行使用独立 ID，原快照、逐条记录及引用的视觉证据摘要一致。
- 测试命令如下，从仓库根目录执行。

```bash
export JUDGEGATE_WORKSPACE="$HOME/projects/JudgeGate-day0"
export PYTHONPATH=src
.venv/bin/python -m unittest discover -s tests/unit
.venv/bin/python -m unittest discover -s tests/integration
```

## 8B 独立端点资源

两张 NVIDIA RTX 5880 Ada 各有 49,140 MiB 显存，检查时剩余 **1,737 MiB** 和 **2,504 MiB**。两个 vLLM 张量并行 worker 各占 45,982 MiB，27B 的 `/health` 返回 200，`/v1/models` 返回拟冻结模型 ID。Docker daemon 为 active，当前用户访问 Docker socket 被拒绝，具体容器参数和挂载配置无法核验。主机约有 228 GiB 可用内存和 1.9 TiB 可用磁盘。

已知 Qwen3-VL-8B-Instruct 缓存目录仅见 `refs/main`，指向 `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`。在可访问的模型与缓存路径未发现该 revision 的权重分片或配置。无法确认容器内是否另有副本。

**以当前资源，无法确认可在不影响 27B 的前提下加开 8B GPU 端点。** 仅按名义 80 亿参数 × 2 字节计算，BF16 权重约 14.9 GiB，尚未计入运行时或 KV cache。即使合计两张卡的空闲显存也只有约 4.1 GiB。主机 RAM 与磁盘余量无法替代 GPU 显存。8B 不作为本阶段或正式 27B 留出评测的前置条件。

## 已知限制

- 冻结配置以本报告与运行快照为证。留出索引和标签摘要需在正式评测前与本报告核对，现有代码会核对运行的输入摘要，标签恢复仍按当前索引读取。
- Week 2 的失败任务重试范围维持原状。进程若在模型返回后、结果落盘前中断，续跑该样本仍可能发起重复请求。网页运行仅面向 Dev。
- 模拟测试覆盖留出流程，真实 27B 留出推理与试运行耗时留给下一阶段。样本仅代表所选 Subjects2k 子集的主体身份判断。

## 下一阶段正式命令

以下命令供下一阶段授权后执行。本阶段只在临时夹具运行过正式入口。把 `VLLM_BASE_URL` 设为已验证的 27B 端点，使用已有工作区及环境。

```bash
export JUDGEGATE_WORKSPACE="$HOME/projects/JudgeGate-day0"
export PYTHONPATH=src
export VLLM_BASE_URL=http://127.0.0.1:8000/v1
export VLLM_MODEL=Qwen/Qwen3.8-27B-FP8
git rev-parse HEAD

.venv/bin/python scripts/run_batch.py --split frozen_test --unlock-frozen-test --arm v1_direct --deployment "$VLLM_MODEL"
.venv/bin/python scripts/run_batch.py --split frozen_test --unlock-frozen-test --arm v3_crop_only --deployment "$VLLM_MODEL"
.venv/bin/python scripts/run_batch.py --split frozen_test --unlock-frozen-test --arm v4_crop_metric --deployment "$VLLM_MODEL"
```

先记录各命令输出的实际运行 ID。只有任务中断时用原运行 ID 续跑。待运行完成后，设置 `V1_RUN_ID`、`V3_RUN_ID`、`V4_RUN_ID` 为对应正式运行 ID，再比较。

```bash
# 中断续跑时，将 INTERRUPTED_RUN_ID 设为原运行 ID
.venv/bin/python scripts/run_batch.py --resume "$INTERRUPTED_RUN_ID" --unlock-frozen-test

.venv/bin/python scripts/compare_runs.py --old "$V1_RUN_ID" --new "$V3_RUN_ID"
.venv/bin/python scripts/compare_runs.py --old "$V3_RUN_ID" --new "$V4_RUN_ID"
.venv/bin/streamlit run apps/workbench.py --server.address 127.0.0.1
```
