"""Run the four Dev cache experiments in a new external workspace."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from judgegate.datasets.loader import load_inputs, split_index
from judgegate.pipeline.evidence import digest


ROOT = Path(__file__).resolve().parents[2]
DATA = Path("datasets/subjects2k/week1")
WEIGHTS = Path("models/rmbg-1.4/model.onnx")


def prepare_workspace(workspace, source):
    protected = [ROOT, source]
    if os.environ.get("JUDGEGATE_WORKSPACE"):
        protected.append(Path(os.environ["JUDGEGATE_WORKSPACE"]).expanduser().resolve())
    if any(workspace.is_relative_to(path) or path.is_relative_to(workspace) for path in protected):
        raise ValueError("benchmark workspace must be separate from the checkout, source and JUDGEGATE_WORKSPACE")

    source_data = source / DATA
    index = split_index(source_data, "dev")
    samples = load_inputs(index)
    if not samples or any(sample.split != "dev" for sample in samples.values()):
        raise ValueError("benchmark requires a nonempty Dev index containing only Dev samples")
    if not (source / WEIGHTS).is_file():
        raise ValueError(f"source workspace is missing {WEIGHTS}")

    # An exclusive mkdir prevents reusing an existing database or artifact tree.
    workspace.mkdir(mode=0o700)
    destination_data = workspace / DATA
    destination_index = split_index(destination_data, "dev")
    destination_index.parent.mkdir(parents=True)
    shutil.copyfile(index, destination_index)
    for sample in load_inputs(destination_index).values():
        if sample.split != "dev":
            raise ValueError("copied input index contains a sample outside Dev")
        for image in (sample.reference, sample.test):
            original = (source_data / image.path).resolve()
            if not original.is_relative_to(source_data.resolve()):
                raise ValueError("Dev image path lies outside the source dataset")
            destination = destination_data / image.path
            if not destination.resolve().is_relative_to((destination_data / "media").resolve()):
                raise ValueError("Dev image path must lie under the dataset's media directory")
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, destination)
            if digest(destination) != image.sha256:
                raise ValueError(f"Dev image digest mismatch: {image.path}")
    (workspace / WEIGHTS).parent.mkdir(parents=True)
    shutil.copyfile(source / WEIGHTS, workspace / WEIGHTS)
    shutil.copytree(ROOT / "prompts", workspace / "prompts")
    return len(samples)


def run_group(workspace, group, options):
    log_path = workspace / f"{group}.log"
    command = [
        sys.executable, str(ROOT / "scripts/run_batch.py"), "--workspace", str(workspace),
        "--split", "dev", "--arm", "v3_crop_only",
        "--timings-output", str(workspace / f"{group}.timings.jsonl"), *options,
    ]
    started = perf_counter()
    with log_path.open("x", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    elapsed = perf_counter() - started
    lines = log_path.read_text(encoding="utf-8").splitlines()
    summary = json.loads(lines[-1]) if lines and lines[-1].startswith("{") else {}
    return result.returncode, {"group": group, "process_elapsed_seconds": elapsed, **summary}


def run_experiments(workspace, source, *, endpoint, model, deployment):
    expected = prepare_workspace(workspace, source)
    standard = workspace / "prompts/identity_v1.txt"
    strict = workspace / "prompts/identity_v2_specific_subject.txt"
    fixed = ["--base-url", endpoint, "--model", model, "--deployment", deployment]
    with (workspace / "runs.jsonl").open("x", encoding="utf-8", buffering=1) as history:
        for group, prompt, padding in (("A", standard, "0.1"), ("B", standard, "0.1"),
                                       ("C", strict, "0.1"), ("D", standard, "0.2")):
            code, row = run_group(workspace, group, [*fixed, "--prompt-file", str(prompt), "--crop-padding", padding])
            if "completed" in row:
                history.write(json.dumps(row) + "\n")
            if code or row.get("completed") != expected or row["errors"] or row["degraded"]:
                raise ValueError(f"group {group} did not finish normally; see {workspace / (group + '.log')}")
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="new directory outside the checkout")
    parser.add_argument("--source-workspace", type=Path, required=True, help="read-only source of Dev images and RMBG weights")
    parser.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL"))
    parser.add_argument("--model", default=os.environ.get("VLLM_MODEL"))
    parser.add_argument("--deployment")
    args = parser.parse_args()
    if not args.base_url or not args.model:
        parser.error("provide --base-url and --model or set VLLM_BASE_URL and VLLM_MODEL")
    try:
        run_experiments(args.workspace.expanduser().resolve(), args.source_workspace.expanduser().resolve(),
                        endpoint=args.base_url, model=args.model, deployment=args.deployment or args.model)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
