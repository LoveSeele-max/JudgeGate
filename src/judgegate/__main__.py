"""Run the Week 1 direct judge on one Dev sample."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx2

from judgegate.datasets.loader import load_inputs
from judgegate.llm.client import DEFAULT_PROMPT, JudgeConfig, VllmJudge
from judgegate.schemas import RunMeta, ToolEvidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=os.environ.get("JUDGEGATE_WORKSPACE"))
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL"))
    parser.add_argument("--model", default=os.environ.get("VLLM_MODEL"))
    args = parser.parse_args()
    if args.workspace is None or not args.base_url or not args.model:
        parser.error("provide --workspace, --base-url and --model or set JUDGEGATE_WORKSPACE, VLLM_BASE_URL and VLLM_MODEL")

    data = args.workspace.expanduser() / "datasets" / "subjects2k"
    try:
        sample = load_inputs(data / "indexes" / "inputs.jsonl")[args.sample_id]
    except (OSError, KeyError, ValueError) as error:
        parser.error(f"could not load the sample: {error}")
    if sample.split != "dev":
        parser.error("only Dev samples are enabled in this command")

    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%dT%H%M%SZ}_{uuid4().hex[:12]}_v1_direct"
    config = JudgeConfig(dataset_root=data, model=args.model, prompt=DEFAULT_PROMPT)
    metadata = RunMeta(
        run_id=run_id, sample_id=sample.sample_id, started_at=started,
        model=config.model, prompt=config.prompt, image_max_edge=config.image_max_edge,
        max_attempts=config.max_attempts, timeout_seconds=90.0,
    )
    api_key = os.environ.get("JUDGEGATE_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        with httpx2.Client(
            base_url=args.base_url.rstrip("/") + "/", timeout=metadata.timeout_seconds,
            headers=headers, trust_env=False,
        ) as http:
            result, request = VllmJudge(http).judge(sample, ToolEvidence(), config)
    except (OSError, ValueError) as error:
        parser.error(f"could not prepare the judgment: {error}")

    run_dir = args.workspace.expanduser() / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "run_meta.json").write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps({
        "request": request, "result": result.model_dump(mode="json"),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {"run_id": run_id, "sample_id": sample.sample_id, "status": result.status}
    if result.judgment is not None:
        summary.update(result.judgment.model_dump())
    elif result.attempts:
        summary["error"] = result.attempts[-1].error_kind
    print(json.dumps(summary, ensure_ascii=False))
    return 1 if result.status == "ERROR" else 0


if __name__ == "__main__":
    raise SystemExit(main())
