"""Import a small, revision-pinned Subjects2k Dev sample for Day 0."""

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


def prepare(output, limit):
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
            pair_id = row["pair_id"]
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
            except (OSError, ValueError) as error:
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

        write_jsonl(staged / "indexes" / "inputs.jsonl", inputs)
        write_jsonl(staged / "indexes" / "labels_external.jsonl", labels)
        write_jsonl(staged / "manifests" / "issues.jsonl", issues)
        manifest = {
            "dataset": DATASET, "revision": REVISION, "source_split": SOURCE_SPLIT,
            "project_split": "dev", "requested": limit, "imported": len(inputs),
            "issues": len(issues), "source_fields": list(rows.features),
        }
        (staged / "manifests" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)
    print(json.dumps(manifest))
    return len(inputs) == limit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    raise SystemExit(0 if prepare(args.output, args.limit) else 1)
