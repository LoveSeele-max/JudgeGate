# Day 0 服务器说明

本机沿用项目的 `.venv`，已核对 Python 3.11.15。Day 0 使用的依赖版本见 `pyproject.toml` 的 `day0` 组。

通过本机服务的 `/v1/models` 核实模型 ID 为 `Qwen/Qwen3.8-27B-FP8`。基础地址由探测脚本的 `--base-url` 传入。服务若需要令牌，可用 `JUDGEGATE_API_KEY` 环境变量传入。现有用户无权读取 Docker daemon 状态。

检查到本机模型缓存位于 `~/.cache/huggingface/hub`，备用 Qwen3-VL-8B-Instruct 缓存位于 `~/.cache/huggingface-qwen/hub`。导入命令为当前进程选择已有的 Hugging Face 缓存和官方入口。此机器的 `ALL_PROXY` SOCKS URL 格式与当前 HTTP 客户端不兼容，示例在导入进程内取消该变量。

本机外部工作区为 `~/projects/JudgeGate-day0/`。在其他环境可把 `JUDGEGATE_WORKSPACE` 设为自己的绝对路径。已有数据可以直接用于探测，首次导入时执行下面的导入命令。

```bash
export JUDGEGATE_WORKSPACE="$HOME/projects/JudgeGate-day0"
export VLLM_BASE_URL=http://127.0.0.1:8000/v1
export VLLM_MODEL=Qwen/Qwen3.8-27B-FP8
dataset_dir="$JUDGEGATE_WORKSPACE/datasets/subjects2k"

env -u ALL_PROXY -u all_proxy HF_ENDPOINT=https://huggingface.co HF_HOME="$HOME/.cache/huggingface" \
  .venv/bin/python scripts/prepare_data.py --output "$dataset_dir" --limit 3
```

探测示例使用已导入的索引，新一轮使用新的探测 ID。

```bash
probe_id=probe-02
.venv/bin/python scripts/day0_vllm_probe.py \
  --base-url "$VLLM_BASE_URL" --model "$VLLM_MODEL" \
  --data-root "$dataset_dir" \
  --inputs "$dataset_dir/indexes/inputs.jsonl" --labels "$dataset_dir/indexes/labels_external.jsonl" \
  --sample-id subjects2k_000028 --role-sample-id subjects2k_000088 \
  --output "$JUDGEGATE_WORKSPACE/day0/probes/$probe_id" \
  --preview "$JUDGEGATE_WORKSPACE/day0/previews/$probe_id/crop_sheet.png"
```

探测目录内含模型响应、图片哈希、用量和耗时。外部工作区的 `runs/` 用于后续批量评测，`cache/`、`artifacts/` 和 `db/` 用于缓存、中间产物和运行数据库。

## Week 1 视觉工具

现有 `.venv` 使用 CPU 版 PyTorch 2.9.1、Transformers 5.19.0 和 ONNX Runtime 1.32.0。完整直接依赖见 `pyproject.toml` 的 `vision` 组。准备新环境时可先安装 CPU 版 PyTorch，再安装项目依赖。

```bash
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cpu 'torch==2.9.1+cpu'
uv pip install --python .venv/bin/python -e '.[day0,vision]'
```

模型文件放在 `$JUDGEGATE_WORKSPACE/models/` 下，运行快照会记录权重摘要。

| 文件 | Hugging Face 来源与版本 | 权重 SHA-256 |
| --- | --- | --- |
| `rmbg-1.4/model.onnx` | `briaai/RMBG-1.4` 的 `onnx/model.onnx`，revision `da1d078376e6691105a5530a374a010627fc60b5` | `8cafcf770b06757c4eaced21b1a88e57fd2b66de01b8045f35f01535ba742e0f` |
| `dinov2-small/config.json`、`dinov2-small/model.safetensors` | `facebook/dinov2-small`，revision `ed25f3a31f01632728cabb09d1542f84ab7b0056` | `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`（权重） |

- V3 在两张整图之后附上左右标记的主体裁图。RMBG 在 CPU 上生成 Mask，映射回原图后按 0.5 阈值计算 BBox，RGB 裁图默认向外扩 10%。
- V4 复用 V3 图片。DINOv2-small 使用归一化的 CLS 向量分别计算整图和灰底前景的余弦，向模型传入灰底前景相似度，并保存两个数值和差值。灰底像素值为 127。
- 分割结果为空，或出现两块明显分离的大前景时，V3/V4 保留整图判决。DINOv2 无法计算时，V4 保留 V3 裁图证据。连通区域检查将至少占整图 1%、且至少为最大区域面积 25% 的第二块区域视为有歧义。
