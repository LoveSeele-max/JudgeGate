"""Import a revision-pinned Subjects2k sample with optional Frozen Test."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import Image, load_dataset
from PIL import ImageOps


DATASET = "chaenayo/Subjects2k"
REVISION = "22d6445550c1b4418110f1bd0f277d75ac1b4bd6"
SOURCE_SPLIT = "test"


def image_record(image, relative_path, directory):
    with image:
        image.load()
        ImageOps.exif_transpose(image).convert("RGB").save(directory / relative_path)
    return {
        "path": relative_path.as_posix(),
        "sha256": hashlib.sha256((directory / relative_path).read_bytes()).hexdigest(),
    }


def external_label(row, sample_id):
    votes = row["human_votes"]
    total = row["num_human_votes"]
    agreement = row["human_agreement"]
    label = row["binary_label"]
    if not votes or len(votes) != total or any(vote not in (0, 1) for vote in votes):
        raise ValueError("missing or inconsistent human votes")
    if agreement is None or not math.isclose(agreement, sum(votes) / total, abs_tol=1e-6):
        raise ValueError("human_agreement differs from the mean of human_votes")
    if label != int(5 * sum(votes) >= 4 * total):
        raise ValueError("binary_label differs from the official 80% cutoff")
    return {
        "sample_id": sample_id,
        "binary_label": label,
        "human_votes": votes,
        "human_agreement": agreement,
        "num_human_votes": total,
    }


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def write_splits(staged, inputs, labels, frozen_count, baseline_path):
    from judgegate.datasets.loader import load_inputs
    from judgegate.datasets.split import split_samples
    from judgegate.schemas import EvalSample

    baseline = load_inputs(baseline_path)
    if not baseline:
        raise ValueError("Dev baseline is empty")
    samples = [EvalSample.model_validate(row) for row in inputs]
    assignments = split_samples(samples, frozen_count, baseline)
    splits = {}
    label_by_id = {label["sample_id"]: label for label in labels}
    for name in ("dev", "frozen_test"):
        directory = staged / "indexes" / name
        directory.mkdir()
        rows = [{**row, "split": name} for row in inputs if assignments[row["sample_id"]] == name]
        ids = [row["sample_id"] for row in rows]
        files = {"inputs.jsonl": rows, "labels_external.jsonl": [label_by_id[sample_id] for sample_id in ids]}
        for filename, content in files.items():
            write_jsonl(directory / filename, content)
        splits[name] = {
            "samples": len(ids),
            "image_files": 2 * len(ids),
            "sample_ids": ids,
            "index_sha256": {
                filename: hashlib.sha256((directory / filename).read_bytes()).hexdigest() for filename in files
            },
        }
    split_manifest = {
        "method": "source order with pair_id and image SHA-256 connected groups",
        "baseline_dev_ids": list(baseline),
        "splits": splits,
    }
    (staged / "manifests" / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return {name: split["samples"] for name, split in splits.items()}


def prepare(output, limit, *, frozen_count=0, baseline_path=None):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = load_dataset(DATASET, revision=REVISION, split=SOURCE_SPLIT, streaming=True, token=False)
    for field in ("reference_image", "test_image"):
        rows = rows.cast_column(field, Image(decode=False))

    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "subjects2k"
        for name in ("media", "indexes", "manifests"):
            (staged / name).mkdir(parents=True)
        inputs, labels, issues = [], [], []
        seen = set()
        for row in rows:
            pair_id = row.get("pair_id")
            try:
                if not isinstance(pair_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", pair_id):
                    raise ValueError("missing or invalid pair_id")
                if pair_id in seen:
                    raise ValueError("duplicate pair_id")
                sample_id = f"subjects2k_{pair_id}"
                label = external_label(row, sample_id)
                reference_path = Path("media") / f"{sample_id}_reference.png"
                test_path = Path("media") / f"{sample_id}_test.png"
                decoder = Image()
                for field in ("reference_image", "test_image"):
                    if not row[field] or not row[field].get("bytes"):
                        raise ValueError(f"missing embedded bytes for {field}")
                try:
                    first = image_record(decoder.decode_example(row["reference_image"]), reference_path, staged)
                    second = image_record(decoder.decode_example(row["test_image"]), test_path, staged)
                except (OSError, ValueError):
                    (staged / reference_path).unlink(missing_ok=True)
                    (staged / test_path).unlink(missing_ok=True)
                    raise
            except (OSError, KeyError, TypeError, ValueError) as error:
                issues.append({"pair_id": pair_id, "reason": str(error)})
                continue
            seen.add(pair_id)
            inputs.append({
                "sample_id": sample_id, "pair_id": pair_id, "split": "dev",
                "reference": first, "test": second,
            })
            labels.append(label)
            if len(inputs) == limit:
                break

        write_jsonl(staged / "manifests" / "issues.jsonl", issues)
        manifest = {
            "dataset": DATASET, "revision": REVISION, "source_split": SOURCE_SPLIT,
            "project_split": "dev", "requested": limit, "imported": len(inputs),
            "issues": len(issues), "source_fields": list(rows.features),
        }
        if frozen_count:
            if len(inputs) != limit:
                raise ValueError(f"wanted {limit} complete pairs, found {len(inputs)}")
            manifest["project_splits"] = write_splits(staged, inputs, labels, frozen_count, baseline_path)
            del manifest["project_split"]
        else:
            write_jsonl(staged / "indexes" / "inputs.jsonl", inputs)
            write_jsonl(staged / "indexes" / "labels_external.jsonl", labels)
        (staged / "manifests" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    print(json.dumps(manifest))
    return len(inputs) == limit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--frozen-test-count", type=int, default=0)
    parser.add_argument("--dev-baseline", type=Path)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if not 0 <= args.frozen_test_count < args.limit:
        parser.error("--frozen-test-count must be nonnegative and smaller than --limit")
    if bool(args.frozen_test_count) != bool(args.dev_baseline):
        parser.error("--frozen-test-count and --dev-baseline must be supplied together")
    try:
        success = prepare(
            args.output, args.limit, frozen_count=args.frozen_test_count, baseline_path=args.dev_baseline,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    raise SystemExit(0 if success else 1)
