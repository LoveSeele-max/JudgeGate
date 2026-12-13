# Week 2 交付与验收

原版 V3 是当前 Dev 主基线。严格身份 Prompt 作为独立负结果保留，两次运行仍使用 `v3_crop_only`。评测使用固定 revision `22d6445550c1b4418110f1bd0f277d75ac1b4bd6` 的 Subjects2k 自选 Dev 子集，共 20 对，7 对官方 PASS、13 对官方 FAIL。

| 版本 | Run ID | Prompt 版本 | Accuracy | Precision | PASS Recall | F1 | False PASS | False FAIL | FAIL Recall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 | `20261213T075107Z_e38b51f8b14d_v1_direct` | `identity_v1` | 10/20 | 38.5% | 71.4% | 50.0% | 8 | 2 | 38.5% |
| 原版 V3 | `20261213T075150Z_8a8b655e47ce_v3_crop_only` | `identity_v1` | 12/20 | 45.5% | 71.4% | 55.6% | 6 | 2 | 53.8% |
| V4 | `20261213T075323Z_3a15fd0d1a88_v4_crop_metric` | `identity_v1` | 10/20 | 38.5% | 71.4% | 50.0% | 8 | 2 | 38.5% |
| 严格身份 V3 | `20261213T094431Z_27cfd6b2a4af_v3_crop_only` | `identity_v2_specific_subject` | 10/20 | 20.0% | 14.3% | 16.7% | 4 | 6 | 69.2% |

V1 和 V4 的 PASS 类 F1 按 `2×TP/(2×TP+FP+FN)` 计算为 50.0%（TP=5、FP=8、FN=2）。

| 对比 | 救回总数 | 改坏总数 | 共同正确 | 共同错误 | 净收益 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 → V3 | 3 | 1 | 9 | 7 | +2 |
| V3 → V4 | 0 | 2 | 10 | 8 | −2 |
| V3 → 严格身份 V3 | 2 | 4 | 8 | 6 | −2 |

四组实际 VLM 请求分别为 18、18、18、20，Token 分别为 11,453、16,172、17,027、19,340。四组均无重试、ERROR 或工具降级。严格身份实验纠正了两条漏放，新增四条误拦。`subjects2k_000088` 仍被判为 PASS，官方为 FAIL，肯定票 2/6。

## 启动与复现

依赖见 `pyproject.toml` 和[服务器说明](SERVER_SETUP.md)。从仓库根目录使用已有 `.venv`。

```bash
export JUDGEGATE_WORKSPACE="$HOME/projects/JudgeGate-day0"
export PYTHONPATH=src
.venv/bin/streamlit run apps/workbench.py --server.address 127.0.0.1
```

在「实验运行」选择完整的 V1、V3 或 V4 Dev 基线。修改 Prompt 副本后可提交单条或完整批次。任务在独立进程运行，网页每两秒从 SQLite 刷新进度。重复提交相同基线、Prompt 和样本范围会打开这组配置的最新任务。任务中断时可在同一运行 ID 下继续，已保存的结果会跳过。结束后点「打开新旧结果对比」，再在「版本回归」和「证据回放」查看结果。服务端如需鉴权，从环境变量读取 `JUDGEGATE_API_KEY`。

已结束且含 ERROR 的任务可点「重试失败样本」。重试保留相同配置与样本范围，创建带 `retry_of_run_id` 的独立运行。原运行的 PASS 和 FAIL 判决及证据直接复用，只有 ERROR 样本重新进入原管线，仍可命中裁判缓存。同一次失败的重复点击共享一个重试任务。如果重试再次失败，可从这次失败发起下一次重试。任务页展示来源、完成数、错误数、复用数与实际请求数，结果对比默认打开原失败运行和重试运行。

```bash
.venv/bin/python scripts/compare_runs.py \
  --old 20261213T075150Z_8a8b655e47ce_v3_crop_only \
  --new 20261213T094431Z_27cfd6b2a4af_v3_crop_only
.venv/bin/python -m unittest discover -s tests/unit
.venv/bin/python -m unittest discover -s tests/integration
```

24 项单元测试和 15 项集成测试均通过。集成测试包含真实四组基准回放、临时 SQLite 与本地模拟模型的 AppTest、单条和全量重跑、并发去重、标签恢复和 Dev 范围限制。模拟服务返回三次 HTTP 503 后恢复，单条重试用 1 次请求成功。两条样本的部分失败批次复用 1 条原判决，4 个并发重试调用只创建 1 个新运行，只发出 1 次新请求。源运行和逐条记录均保持原样。此前用真实 V3 的 `subjects2k_000088` 做过隔离副本冒烟，VLM 缓存 1/1、RMBG 2/2、裁图 1/1 命中，实际请求 0，原数据库以只读模式打开。

## 已知局限

- 20 对 Dev 只反映该子集，指标针对主体身份保持。视角、遮挡与细粒度特征不足时，官方投票也可能分歧。
- 运行结果依赖本机外部工作区。标签副本缺失时仍可回放，恢复同一标签索引后刷新即可算分。历史结果中的 Token 和 VLM 延迟仅使用本次实际尝试的记录，缓存响应的历史成本不重复累计。
- 网页面向本机或经 SSH 转发的单用户使用。任务日志位于外部工作区 `runs/<run_id>/worker.log`。逐条已落库结果可以续跑，进程在请求后、落库前被终止时该条可能重新请求。

## 第三周拟冻结配置

- 继续使用 `Qwen/Qwen3.8-27B-FP8` 及 Week 2 快照中的同名部署标识。主基线 `v3_crop_only` 使用 [identity_v1](../prompts/identity_v1.txt)，V1 和 V4 沿用同一基础 Prompt 作对照。
- 整图顺序为 Reference、Test，再附 V3/V4 左右标记裁图。长边 768，temperature 0，最多 768 输出 Token，最多 3 次尝试，单次超时 90 秒，返回现有 JSON 输出。
- RMBG 1.4 阈值 0.5、裁图外扩 0.1。V4 采用现有 DINOv2-small CLS 余弦和灰底 127。权重摘要见[服务器说明](SERVER_SETUP.md)。
- 演示样本 `subjects2k_000088` 展示同类边柜漏放和严格规则的负结果，`subjects2k_000644` 展示 V3 救回及 V4 回退，`subjects2k_000028` 展示严格规则新增误拦。

本轮只执行 Dev 工作。Frozen Test 正式评测留待第三周。
