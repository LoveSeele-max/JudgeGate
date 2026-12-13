"""Run or resume a Week 1 Dev batch."""

import argparse
import json
import os
import time
from pathlib import Path

from judgegate.llm.client import DEFAULT_PROMPT
from judgegate.pipeline.runner import begin_run, execute_run
from judgegate.storage.repository import open_database


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=os.environ.get("JUDGEGATE_WORKSPACE"))
    parser.add_argument("--split", choices=["dev"])
    parser.add_argument("--arm", choices=["v1_direct"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", metavar="RUN_ID")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--deployment", help="Change this value when replacing a model behind the same endpoint")
    parser.add_argument("--prompt-file", type=Path)
    args = parser.parse_args()
    if args.workspace is None:
        parser.error("provide --workspace or set JUDGEGATE_WORKSPACE")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.resume and any((
        args.split, args.arm, args.limit, args.base_url, args.model, args.deployment, args.prompt_file,
    )):
        parser.error("--resume reads the original run settings; supply only --workspace and --resume")

    workspace = args.workspace.expanduser().resolve()
    started = time.monotonic()
    run_id = args.resume
    try:
        with open_database(workspace / "db" / "judgegate.sqlite") as db:
            if run_id is None:
                endpoint = args.base_url or os.environ.get("VLLM_BASE_URL")
                model = args.model or os.environ.get("VLLM_MODEL")
                if not endpoint or not model:
                    parser.error("provide --base-url and --model or set VLLM_BASE_URL and VLLM_MODEL")
                prompt = args.prompt_file.read_text(encoding="utf-8").strip() if args.prompt_file else DEFAULT_PROMPT
                if not prompt:
                    parser.error("the judgment prompt must be nonempty")
                run_id = begin_run(
                    db, data=workspace / "datasets" / "subjects2k" / "week1",
                    endpoint=endpoint, model=model, deployment=args.deployment or model,
                    prompt=prompt, limit=args.limit,
                )
            print(json.dumps({"run_id": run_id}), flush=True)
            summary = execute_run(
                db, workspace, run_id, api_key=os.environ.get("JUDGEGATE_API_KEY"),
                on_result=lambda sample_id, status: print(f"{sample_id} {status}", flush=True),
            )
    except KeyboardInterrupt:
        print(f"Interrupted. Resume with --resume {run_id}", flush=True)
        return 130
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({
        "run_id": run_id, **summary, "degraded": 0,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }))
    return int(summary["errors"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
