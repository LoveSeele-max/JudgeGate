"""Run or resume a Dev or explicitly unlocked Frozen Test batch."""

import argparse
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

from judgegate.datasets.loader import EVAL_SPLITS
from judgegate.experiments import BASE_PROMPT_VERSION, DEV_ARMS
from judgegate.llm.client import DEFAULT_PROMPT
from judgegate.pipeline.evidence import digest, dino_fingerprint
from judgegate.pipeline.runner import begin_run, execute_run
from judgegate.storage.repository import open_database


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=os.environ.get("JUDGEGATE_WORKSPACE"))
    parser.add_argument("--split", choices=EVAL_SPLITS)
    parser.add_argument("--unlock-frozen-test", action="store_true", help="authorize a Frozen Test run or resume")
    parser.add_argument("--arm", choices=DEV_ARMS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", metavar="RUN_ID")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--deployment", help="Change this value when replacing a model behind the same endpoint")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--crop-padding", type=float)
    parser.add_argument("--timings-output", type=Path, help="new JSONL file for per-sample Dev timings")
    args = parser.parse_args()
    if args.workspace is None:
        parser.error("provide --workspace or set JUDGEGATE_WORKSPACE")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.crop_padding is not None and not 0 <= args.crop_padding <= 1:
        parser.error("--crop-padding must be between 0 and 1")
    if args.timings_output is not None and (args.resume or args.split == "frozen_test"):
        parser.error("--timings-output is only available for new Dev runs")
    if args.resume and any((
        args.split, args.arm, args.limit, args.base_url, args.model, args.deployment, args.prompt_file,
        args.crop_padding is not None,
    )):
        parser.error("--resume reads the original run settings; add --unlock-frozen-test for a holdout run")
    if not args.resume:
        if args.unlock_frozen_test != (args.split == "frozen_test"):
            parser.error("use --split frozen_test and --unlock-frozen-test together")
        if args.split == "frozen_test" and args.limit is not None:
            parser.error("Frozen Test requires the full index; omit --limit")

    workspace = args.workspace.expanduser().resolve()
    started = time.monotonic()
    run_id = args.resume
    try:
        timing_output = (
            args.timings_output.open("x", encoding="utf-8", buffering=1)
            if args.timings_output is not None else nullcontext()
        )
        with timing_output as timings, open_database(workspace / "db" / "judgegate.sqlite") as db:
            def record_timing(run_id, sample_id, elapsed_seconds):
                timings.write(json.dumps({
                    "run_id": run_id, "sample_id": sample_id, "elapsed_seconds": elapsed_seconds,
                }) + "\n")

            if run_id is None:
                endpoint = args.base_url or os.environ.get("VLLM_BASE_URL")
                model = args.model or os.environ.get("VLLM_MODEL")
                if not endpoint or not model:
                    parser.error("provide --base-url and --model or set VLLM_BASE_URL and VLLM_MODEL")
                prompt = args.prompt_file.read_text(encoding="utf-8").strip() if args.prompt_file else DEFAULT_PROMPT
                if not prompt:
                    parser.error("the judgment prompt must be nonempty")
                arm = args.arm or "v1_direct"
                tools = None
                if arm != "v1_direct":
                    weights = workspace / "models" / "rmbg-1.4" / "model.onnx"
                    try:
                        fingerprint = digest(weights)
                    except OSError:
                        fingerprint = None
                    tools = {
                        "rmbg_weights": str(weights),
                        "rmbg_sha256": fingerprint,
                        "threshold": 0.5,
                        "crop_padding": 0.1 if args.crop_padding is None else args.crop_padding,
                    }
                if arm == "v4_crop_metric":
                    dino = workspace / "models" / "dinov2-small"
                    try:
                        fingerprint = dino_fingerprint(dino)
                    except OSError:
                        fingerprint = None
                    tools.update(dino_weights=str(dino), dino_sha256=fingerprint, background_gray=127)
                run_id = begin_run(
                    db, data=workspace / "datasets" / "subjects2k" / "week1",
                    endpoint=endpoint, model=model, deployment=args.deployment or model,
                    prompt=prompt, limit=args.limit, arm=arm, tools=tools,
                    prompt_version=None if args.prompt_file else BASE_PROMPT_VERSION,
                    split=args.split or "dev", unlock_frozen_test=args.unlock_frozen_test,
                )
            print(json.dumps({"run_id": run_id}), flush=True)
            summary = execute_run(
                db, workspace, run_id, api_key=os.environ.get("JUDGEGATE_API_KEY"),
                on_result=lambda sample_id, status: print(f"{sample_id} {status}", flush=True),
                on_timing=record_timing if timings is not None else None,
                unlock_frozen_test=args.unlock_frozen_test,
            )
    except KeyboardInterrupt:
        if run_id:
            unlock = " --unlock-frozen-test" if args.unlock_frozen_test else ""
            print(f"Interrupted. Resume with --resume {run_id}{unlock}", flush=True)
        return 130
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({
        "run_id": run_id, **summary,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }))
    return int(summary["errors"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
