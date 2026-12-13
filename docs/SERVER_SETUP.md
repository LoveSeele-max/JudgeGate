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
