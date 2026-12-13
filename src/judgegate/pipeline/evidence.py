"""Build and retain foreground and crop evidence outside the repository."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from judgegate.media.image_io import load_image
from judgegate.media.visualization import foreground_overlay
from judgegate.schemas import ImageRef, ToolEvidence
from judgegate.tools.dino_metric import DinoMetric
from judgegate.tools.fg_segment import EvidenceError, Foreground, Rmbg, require_single_foreground
from judgegate.tools.subject_crop import crop_pair, padded_box


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def step_key(*values) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def artifact(directory, build):
    if directory.is_dir():
        return True
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        item = Path(temporary) / "result"
        item.mkdir()
        build(item)
        try:
            item.rename(directory)
        except OSError:
            if not directory.is_dir():
                raise
            return True
    return False


class CropTools:
    def __init__(self, workspace, snapshot):
        self.root = workspace / "artifacts"
        self.options = snapshot["tools"]
        self.dataset = Path(snapshot["dataset_root"])
        self.rmbg = None
        self.dino = None

    def segment(self, image, source):
        options = self.options
        key = step_key("rmbg-1.4/v1", options["rmbg_sha256"], options["threshold"], source.sha256)
        directory = self.root / "masks" / key

        def build(output):
            if self.rmbg is None:
                weights = Path(options["rmbg_weights"])
                if digest(weights) != options["rmbg_sha256"]:
                    raise EvidenceError("RMBG weight digest changed")
                try:
                    self.rmbg = Rmbg(weights)
                except Exception as error:
                    raise EvidenceError(f"RMBG could not load its weights: {error}") from error
            subject = self.rmbg.segment(image, options["threshold"])
            subject.mask.save(output / "mask.png")
            foreground_overlay(image, subject).save(output / "overlay.png")
            (output / "mask.json").write_text(json.dumps({
                "bbox": subject.bbox, "area_fraction": subject.area_fraction,
            }), encoding="utf-8")

        hit = artifact(directory, build)
        meta = json.loads((directory / "mask.json").read_text())
        with Image.open(directory / "mask.png") as mask:
            foreground = Foreground(mask.copy(), tuple(meta["bbox"]), meta["area_fraction"])
        if foreground.mask.size != image.size or foreground.mask.getbbox() != foreground.bbox:
            raise EvidenceError("saved mask and bounding box do not match the source image")
        return foreground, key, {"path": str(directory.relative_to(self.root)), "cache_hit": hit, **meta}

    def build(self, sample, trace):
        sources = (sample.reference, sample.test)
        images = [load_image(self.dataset, source) for source in sources]
        subjects = []
        keys = []
        for role, image, source in zip(("reference", "test"), images, sources):
            subject, key, detail = self.segment(image, source)
            trace[role] = detail
            require_single_foreground(subject)
            subjects.append(subject)
            keys.append(key)

        padding = self.options["crop_padding"]
        boxes = [padded_box(subject.bbox, image.size, padding) for image, subject in zip(images, subjects)]
        key = step_key("subject-crop/v1", keys, padding)
        directory = self.root / "crops" / key

        def build(output):
            crops = [image.crop(box) for image, box in zip(images, boxes)]
            for role, crop in zip(("reference", "test"), crops):
                crop.save(output / f"{role}.png")
            crop_pair(*crops).save(output / "pair.png")

        hit = artifact(directory, build)
        sheet = directory / "pair.png"
        trace["crop"] = {"path": str(sheet.relative_to(self.root)), "cache_hit": hit, "boxes": boxes}
        evidence = ToolEvidence(crop_sheet=ImageRef(path=str(sheet.relative_to(self.root)), sha256=digest(sheet)))
        if "dino_weights" in self.options:
            try:
                metric = self.metric(images, subjects, boxes, key, trace)
            except (OSError, ValueError) as error:
                trace["degradation"] = {"actual_arm": "v3_crop_only", "reason": str(error)}
            else:
                evidence = ToolEvidence(
                    crop_sheet=evidence.crop_sheet,
                    cosine_raw=metric["cosine_raw"],
                    cosine_masked=metric["cosine_masked"],
                )
        return evidence

    def metric(self, images, subjects, boxes, crop_key, trace):
        options = self.options
        key = step_key("dinov2-small/cls/v1", options["dino_sha256"], options["background_gray"], crop_key)
        directory = self.root / "dino" / key

        def build(output):
            if self.dino is None:
                weights = Path(options["dino_weights"])
                if dino_fingerprint(weights) != options["dino_sha256"]:
                    raise EvidenceError("DINOv2 weight digest changed")
                try:
                    self.dino = DinoMetric(weights)
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    raise EvidenceError(f"DINOv2 could not load its weights: {error}") from error
            try:
                metric = self.dino.compare(images, subjects, boxes, options["background_gray"])
            except RuntimeError as error:
                raise EvidenceError(f"DINOv2 inference failed: {error}") from error
            (output / "metric.json").write_text(json.dumps(metric), encoding="utf-8")

        hit = artifact(directory, build)
        path = directory / "metric.json"
        metric = json.loads(path.read_text())
        try:
            for name in ("cosine_raw", "cosine_masked"):
                if not -1 <= metric[name] <= 1:
                    raise EvidenceError("invalid cached DINOv2 cosine")
            if abs(metric["cosine_delta"] - (metric["cosine_masked"] - metric["cosine_raw"])) > 1e-9:
                raise EvidenceError("invalid cached DINOv2 cosine delta")
        except (KeyError, TypeError) as error:
            raise EvidenceError("incomplete cached DINOv2 result") from error
        trace["metric"] = {"path": str(path.relative_to(self.root)), "cache_hit": hit, **metric}
        return metric


def dino_fingerprint(directory):
    return step_key(*(digest(directory / filename) for filename in ("config.json", "model.safetensors")))
