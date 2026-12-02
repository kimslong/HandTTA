"""Read a target or source stream of one RGB crop per hand."""

from dataclasses import dataclass
import json
from pathlib import Path

from PIL import Image, ImageOps


@dataclass(frozen=True)
class HandCrop:
    id: str
    image: Path
    right: bool
    teacher_image: Path | None


def read_manifest(path):
    records, seen = [], set()
    parent = path.resolve().parent
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            sample_id, image = row["id"], row["image"]
            right = row.get("right", True)
            teacher = row.get("teacher_image")
            if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in seen:
                raise ValueError("id must be a unique non-empty string")
            if not isinstance(right, bool):
                raise ValueError("right must be a JSON boolean")
            if not isinstance(image, str) or not image.strip():
                raise ValueError("image must be a non-empty path")
            if teacher is not None and (not isinstance(teacher, str) or not teacher.strip()):
                raise ValueError("teacher_image must be a non-empty path")
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
        seen.add(sample_id)
        records.append(HandCrop(sample_id, parent / Path(image).expanduser(), right,
                                None if teacher is None else parent / Path(teacher).expanduser()))
    if not records:
        raise ValueError(f"No hand crops in {path}")
    return records


def batches(records, size):
    for start in range(0, len(records), size):
        yield records[start:start + size]


def read_rgb(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if image.width != image.height:
        raise ValueError(f"Expected a square hand crop: {path}")
    return image
