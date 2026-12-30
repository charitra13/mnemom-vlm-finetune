"""Image auditing, EXIF normalization, page-level splitting, and VLM chat dataset export."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from .schema import SYSTEM_PROMPT, USER_PROMPT, BillExtraction, to_canonical_json

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
EXIF_ORIENTATION_TAG = 274
MIN_RECOMMENDED_LONG_EDGE = 1200


@dataclass(frozen=True)
class ImageManifestRow:
    page_id: str
    image_path: str
    relative_path: str
    file_size_bytes: int
    sha256: str
    raw_width: int | None
    raw_height: int | None
    exif_orientation: int | None
    width: int | None
    height: int | None
    low_resolution: bool
    duplicate_of: str | None
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_rgb_image(path: str | Path) -> Image.Image:
    """Open an image and apply EXIF orientation before converting to RGB."""
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_image_dir(
    raw_dir: str | Path,
    *,
    min_long_edge: int = MIN_RECOMMENDED_LONG_EDGE,
) -> tuple[list[ImageManifestRow], dict[str, Any]]:
    """Scan a directory of raw bill photos and return manifest rows + summary stats."""
    root = Path(raw_dir).resolve()
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    seen_hashes: dict[str, str] = {}
    rows: list[ImageManifestRow] = []

    for idx, path in enumerate(files, start=1):
        rel = path.relative_to(root).as_posix()
        page_id = f"page_{idx:04d}_{path.stem}"
        size_bytes = path.stat().st_size
        digest = _file_sha256(path)
        dup_of = seen_hashes.get(digest)
        if dup_of is None:
            seen_hashes[digest] = page_id

        try:
            with Image.open(path) as img:
                raw_w, raw_h = img.size
                exif = img.getexif()
                orientation = int(exif.get(EXIF_ORIENTATION_TAG)) if exif and EXIF_ORIENTATION_TAG in exif else None
                transposed = ImageOps.exif_transpose(img)
                eff_w, eff_h = transposed.size
            low_res = max(eff_w, eff_h) < min_long_edge
            rows.append(
                ImageManifestRow(
                    page_id=page_id,
                    image_path=str(path),
                    relative_path=rel,
                    file_size_bytes=size_bytes,
                    sha256=digest,
                    raw_width=raw_w,
                    raw_height=raw_h,
                    exif_orientation=orientation,
                    width=eff_w,
                    height=eff_h,
                    low_resolution=low_res,
                    duplicate_of=dup_of,
                    error=None,
                )
            )
        except Exception as exc:
            rows.append(
                ImageManifestRow(
                    page_id=page_id,
                    image_path=str(path),
                    relative_path=rel,
                    file_size_bytes=size_bytes,
                    sha256=digest,
                    raw_width=None,
                    raw_height=None,
                    exif_orientation=None,
                    width=None,
                    height=None,
                    low_resolution=False,
                    duplicate_of=dup_of,
                    error=str(exc),
                )
            )

    valid = [r for r in rows if r.error is None]
    rotated = [r for r in valid if r.exif_orientation not in (None, 1)]
    low_res_rows = [r for r in valid if r.low_resolution]
    duplicates = [r for r in rows if r.duplicate_of is not None]
    widths = [r.width for r in valid if r.width is not None]
    heights = [r.height for r in valid if r.height is not None]

    summary = {
        "raw_dir": str(root),
        "total_images": len(rows),
        "valid_images": len(valid),
        "corrupt_images": len(rows) - len(valid),
        "duplicate_images": len(duplicates),
        "exif_rotated_images": len(rotated),
        "low_resolution_images": len(low_res_rows),
        "min_width": min(widths) if widths else None,
        "max_width": max(widths) if widths else None,
        "min_height": min(heights) if heights else None,
        "max_height": max(heights) if heights else None,
    }
    return rows, summary


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return records


def split_records(
    records: list[dict[str, Any]],
    *,
    test_count: int | None = None,
    val_count: int | None = None,
    test_ratio: float = 0.2,
    val_ratio: float = 0.1,
    seed: int = 42,
    group_key: str = "group_id",
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically split records with zero page/group leakage across train/val/test."""
    if not records:
        return {"train": [], "val": [], "test": []}

    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        key = str(rec.get(group_key) or rec.get("page_id") or rec["image_path"])
        grouped.setdefault(key, []).append(rec)

    group_keys = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    total = len(records)
    target_test = test_count if test_count is not None else round(total * test_ratio)
    target_val = val_count if val_count is not None else round(total * val_ratio)

    test_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []

    for gkey in group_keys:
        bucket = grouped[gkey]
        if len(test_rows) < target_test and (len(test_rows) + len(bucket) <= total):
            test_rows.extend(bucket)
        elif len(val_rows) < target_val and (len(test_rows) + len(val_rows) + len(bucket) <= total):
            val_rows.extend(bucket)
        else:
            train_rows.extend(bucket)

    return {"train": train_rows, "val": val_rows, "test": test_rows}


def to_qwen_vl_example(
    *,
    page_id: str,
    image_path: str,
    bill: BillExtraction,
    system_prompt: str = SYSTEM_PROMPT,
    user_prompt: str = USER_PROMPT,
) -> dict[str, Any]:
    """Format one verified bill page into Qwen2.5-VL / Qwen3-VL chat SFT JSONL."""
    return {
        "page_id": page_id,
        "image_path": image_path,
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": user_prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": to_canonical_json(bill)}],
            },
        ],
    }
