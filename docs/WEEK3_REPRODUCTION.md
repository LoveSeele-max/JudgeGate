# Week 3 复现边界与无 GPU 演示

## 本阶段范围

本阶段没有调用真实模型，没有运行 Frozen Test，也没有修改已有真实实验结果。目标是让新目录能够运行通用测试，让没有 GPU 和模型服务的读者能够查看真实历史结果摘要。

## 实际验证环境

- Linux，Python 3.11.15，复用仓库已有 `.venv` 执行测试，未重新安装依赖。
- 代码入口使用 `PYTHONPATH=src`，与 README 命令一致。
- 性能汇总使用外部工作区中的只读 SQLite、`runs.jsonl` 和逐条计时文件。
- 正式工作区只读打开，未写入、未删除、未复制到仓库。

## 历史快照测试边界

`tests/integration/test_workbench.py` 现在只在设置 `JUDGEGATE_HISTORY_WORKSPACE` 且其中存在 `db/judgegate.sqlite` 时执行固定四组快照断言。没有该变量时，测试输出明确的跳过原因。四组历史准确率、账本和 Streamlit 控件断言保留不变。

通用工作台和演示测试不依赖固定 Run ID。新增演示测试使用 `custom-old-run` 和 `custom-new-run`，验证新 Run ID 能够完成回归比较，并验证演示加载不打开数据库。

## 无 GPU 演示

运行以下命令只加载仓库内脱敏导出，不访问正式工作区。

```bash
export PYTHONPATH=src
export JUDGEGATE_DEMO="$PWD/demo/judgegate_demo.json"
.venv-demo/bin/streamlit run apps/workbench.py --server.address 127.0.0.1
```

可使用只含演示依赖的环境打开页面。

```bash
python3.11 -m venv .venv-demo
.venv-demo/bin/python -m pip install -e '.[demo]'
```

本阶段只验证 Linux、Python 3.11，未验证原生 Windows。
该隔离环境使用已有离线依赖缓存完成安装，随后通过演示 AppTest 加载页面。

演示导出由 `scripts/export_demo.py` 从真实运行记录生成，当前仓库中的导出只保留以下字段：

- Run ID、划分、模型 ID、Prompt 摘要、输入清单摘要和样本 ID。
- 公开标签、投票摘要、PASS/FAIL 预测、模型证据文本。
- 请求参数、图片字节摘要、工具缓存状态、实际请求数、Token 和请求耗时。

导出剔除了图片、图片路径、Mask、BBox 文件、裁图、视觉权重、SQLite、端点、凭据和本机绝对路径。页面明确标注“历史实验回放 / DEMO”，没有 Prompt 提交、后台任务、重试或模型请求入口。

## 验证结果

执行命令如下。

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests/unit
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests/integration
PYTHONPATH=src .venv/bin/python scripts/benchmark/summarize.py \
  --workspace "$BENCHMARK_WORKSPACE"
```

单元测试 24 项通过。集成测试 22 项通过。未设置 `JUDGEGATE_HISTORY_WORKSPACE` 时，固定历史快照测试不计入执行并明确跳过。设置该变量后，固定历史快照测试也通过。性能汇总输出 A/B/C/D 四组，结果与 `docs/WEEK3_PERFORMANCE.md` 一致。演示 AppTest 使用非固定 Run ID，加载期间请求数为 0。

## 许可和分发边界

Subjects2k 的数据卡标注 MIT。`facebook/dinov2-small` 标注 Apache-2.0。`briaai/RMBG-1.4` 使用 BRIA 自有模型许可并注明非商业使用条件。仓库不分发原始图像、裁图、Mask、模型权重或原始数据库。需要完整证据回放时，使用者应按固定 revision 和样本 ID 自行获取数据，并自行核对许可。

## 已知限制

- 演示模式没有图片，因此只能查看脱敏文本证据和请求摘要。
- 演示导出是静态快照，不会随外部数据库自动更新。生成新导出前应确认不会把路径、端点、凭据、原图或权重写入文件。
- 完整真实评测仍需要外部数据、工具权重和兼容的多图模型服务。README 中的真实评测命令不会在演示模式下被调用。
