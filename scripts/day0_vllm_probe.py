"""Probe image support with public Dev examples and score the saved judgment."""

import argparse
import base64
import hashlib
import json
import os
import time
from io import BytesIO
from pathlib import Path

import httpx2
from PIL import Image, ImageDraw, ImageOps
from pydantic import BaseModel, ConfigDict, Field


class Judgment(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    identity_preserved: bool
    evidence: str = Field(min_length=1)


def read_index(path):
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        sample_id = row["sample_id"]
        if sample_id in records:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        records[sample_id] = row
    return records


def read_image(directory, record):
    file = (directory / record["path"]).resolve()
    if not file.is_relative_to(directory.resolve()):
        raise ValueError("image path is outside the input directory")
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"image digest mismatch: {file.name}")
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG":
            raise ValueError(f"expected PNG: {file.name}")
        image.verify()
    return data


def crop_sheet(reference, test):
    canvas = Image.new("RGB", (576, 310), "white")
    draw = ImageDraw.Draw(canvas)
    for offset, data, role in ((0, reference, "Reference"), (288, test, "Test")):
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            crop = image.crop((width // 8, height // 8, width - width // 8, height - height // 8))
            canvas.paste(ImageOps.fit(crop, (288, 288)), (offset, 22))
        draw.text((offset + 8, 5), role, fill="black")
    stream = BytesIO()
    canvas.save(stream, format="PNG")
    return stream.getvalue()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def probe(client, output, name, model, prompt, images, *, judge=False):
    content = [{"type": "text", "text": prompt}]
    summaries = []
    for role, data in images:
        content.extend([
            {"type": "text", "text": role},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")}},
        ])
        summaries.append({"role": role, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    payload = {
        "model": model, "messages": [{"role": "user", "content": content}],
        "temperature": 0, "max_tokens": 768,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if judge:
        payload["response_format"] = {"type": "json_object"}
    record = {
        "request": {
            "model": model, "prompt": prompt, "images": summaries,
            "parameters": {key: value for key, value in payload.items() if key not in ("messages", "model")},
        },
    }
    started = time.monotonic()
    try:
        response = client.post("chat/completions", json=payload)
        record["status_code"] = response.status_code
        response.raise_for_status()
        body = response.json()
        choice = body["choices"][0]
        answer = choice["message"]["content"]
        record.update({
            "service_id": body.get("id"), "response_model": body.get("model"),
            "usage": body.get("usage"), "response": answer, "finish_reason": choice.get("finish_reason"),
        })
        if not isinstance(answer, str) or not answer.strip() or choice.get("finish_reason") != "stop":
            raise ValueError("missing, empty or incomplete model response")
        if judge:
            record["prediction"] = Judgment.model_validate_json(answer).model_dump()
    except httpx2.HTTPStatusError as error:
        record["error"] = error.response.text
    except (httpx2.RequestError, ValueError, KeyError, IndexError, TypeError) as error:
        record["error"] = f"{type(error).__name__}: {str(error).splitlines()[0]}"
    record["elapsed_seconds"] = round(time.monotonic() - started, 3)
    write_json(output / f"{name}.json", record)
    print(f"{name}: {'error' if 'error' in record else 'saved'} ({record['elapsed_seconds']}s)", flush=True)
    return record


def run(args):
    inputs = read_index(args.inputs)
    sample = inputs[args.sample_id]
    other = inputs[args.role_sample_id]
    directory = args.data_root or args.inputs.parent
    reference = read_image(directory, sample["reference"])
    test = read_image(directory, sample["test"])
    role_reference = read_image(directory, other["reference"])
    pair = [("Reference", reference), ("Test", test)]
    layout = crop_sheet(reference, test)
    preview = args.preview or args.output / "crop_sheet.png"
    if preview.exists():
        raise FileExistsError(preview)
    args.output.mkdir(parents=True, exist_ok=False)
    preview.parent.mkdir(parents=True, exist_ok=True)
    with preview.open("xb") as file:
        file.write(layout)

    api_key = os.environ.get("JUDGEGATE_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx2.Client(
        base_url=args.base_url.rstrip("/") + "/", headers=headers, timeout=90, trust_env=False,
    ) as client:
        models = client.get("models")
        models.raise_for_status()
        if args.model not in {entry["id"] for entry in models.json()["data"]}:
            raise ValueError("requested model is absent from the endpoint")
        role_prompt = "Describe the main visible subject of Image 1, then Image 2, in a short sentence each."
        probe(client, args.output, "single", args.model, "Briefly describe the main visible subject.", pair[:1])
        probe(client, args.output, "ordered", args.model, role_prompt, [("Image 1", reference), ("Image 2", role_reference)])
        probe(client, args.output, "swapped", args.model, role_prompt, [("Image 1", role_reference), ("Image 2", reference)])
        result = probe(
            client, args.output, "identity", args.model,
            'Does the Test image preserve the identity of the main subject in Reference? '
            'Use visible subject details. Return JSON with a boolean "identity_preserved" '
            'and a short nonempty text field "evidence".',
            pair, judge=True,
        )
        probe(
            client, args.output, "layout", args.model,
            "Identify the main subjects in Reference and Test, then describe the visual details in the third image.",
            [*pair, ("Center crops, reference on the left and test on the right", layout)],
        )

    if "prediction" not in result:
        return 1
    label = read_index(args.labels)[args.sample_id]["binary_label"]
    predicted = result["prediction"]["identity_preserved"]
    alignment = {
        "sample_id": args.sample_id, "binary_label": label,
        "identity_preserved": predicted, "matches": int(predicted) == label,
    }
    write_json(args.output / "alignment.json", alignment)
    print(json.dumps(alignment))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="Base path for image paths in the input index")
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--role-sample-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, help="Crop sheet path, defaults to crop_sheet.png in --output")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    raise SystemExit(run(parser.parse_args()))
