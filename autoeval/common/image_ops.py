from __future__ import annotations

import base64
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image


def load_image(image_path: str | Path) -> Image.Image:
    return Image.open(image_path).convert("RGB")


def resize_for_transport(image: Image.Image, max_side: int = 1024) -> Image.Image:
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return image.resize(new_size, Image.LANCZOS)


def to_data_url(image_path: str | Path, max_side: int = 1024) -> str:
    image = resize_for_transport(load_image(image_path), max_side=max_side)
    if image.mode != "RGB":
        image = image.convert("RGB")
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def clamp_bbox_xyxy(bbox: tuple[float, float, float, float], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = bbox
    x1 = int(max(0, min(width - 1, round(x1))))
    y1 = int(max(0, min(height - 1, round(y1))))
    x2 = int(max(x1 + 1, min(width, round(x2))))
    y2 = int(max(y1 + 1, min(height, round(y2))))
    return x1, y1, x2, y2


def normalized_to_xyxy(bbox: tuple[float, float, float, float], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = bbox
    return clamp_bbox_xyxy((x1 * width, y1 * height, x2 * width, y2 * height), image_size)


def crop_image(image_path: str | Path, bbox: tuple[float, float, float, float], normalized: bool = False) -> Image.Image:
    image = load_image(image_path)
    xyxy = normalized_to_xyxy(bbox, image.size) if normalized else clamp_bbox_xyxy(bbox, image.size)
    return image.crop(xyxy)


def crop_region(image_path: str | Path, region: dict) -> Image.Image:
    cropped, _ = build_region_crop(image_path, region)
    if cropped is not None:
        return cropped
    image = load_image(image_path)
    mask_path = region.get("mask_path")
    if mask_path:
        masked = crop_image_with_mask(
            image=image,
            mask_path=mask_path,
            fallback_bbox=region.get("bbox"),
            normalized_bbox=True,
        )
        if masked is not None:
            return masked
    bbox = region.get("bbox")
    if bbox:
        xyxy = normalized_to_xyxy(tuple(bbox), image.size)
        return image.crop(xyxy)
    return image


def build_region_crop(image_path: str | Path, region: dict) -> tuple[Image.Image | None, dict[str, Any]]:
    image = load_image(image_path)
    mask_path = region.get("mask_path")
    if mask_path:
        masked, crop_box = crop_image_with_mask_details(
            image=image,
            mask_path=mask_path,
        )
        if masked is not None and crop_box is not None:
            return masked, {
                "crop_mode": "mask",
                "mask_path": str(mask_path),
                "crop_box": list(crop_box),
            }
        return None, {
            "crop_mode": "mask_invalid",
            "mask_path": str(mask_path),
        }
    bbox = region.get("bbox")
    if bbox:
        xyxy = normalized_to_xyxy(tuple(bbox), image.size)
        return image.crop(xyxy), {
            "crop_mode": "bbox",
            "crop_box": list(xyxy),
        }
    return None, {"crop_mode": "missing_region"}


def crop_image_with_mask(
    *,
    image: Image.Image,
    mask_path: str | Path,
    fallback_bbox: tuple[float, float, float, float] | list[float] | None = None,
    normalized_bbox: bool = False,
) -> Image.Image | None:
    cropped, _ = crop_image_with_mask_details(
        image=image,
        mask_path=mask_path,
        fallback_bbox=fallback_bbox,
        normalized_bbox=normalized_bbox,
    )
    return cropped


def crop_image_with_mask_details(
    *,
    image: Image.Image,
    mask_path: str | Path,
    fallback_bbox: tuple[float, float, float, float] | list[float] | None = None,
    normalized_bbox: bool = False,
) -> tuple[Image.Image | None, tuple[int, int, int, int] | None]:
    mask = Image.open(mask_path).convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.NEAREST)
    binary_mask = mask.point(lambda value: 255 if value > 0 else 0)
    crop_box = binary_mask.getbbox()
    if crop_box is None and fallback_bbox is not None:
        crop_box = (
            normalized_to_xyxy(tuple(fallback_bbox), image.size)
            if normalized_bbox
            else clamp_bbox_xyxy(tuple(fallback_bbox), image.size)
        )
    if crop_box is None:
        return None, None
    cropped_image = image.crop(crop_box)
    cropped_mask = binary_mask.crop(crop_box)
    background = Image.new("RGB", cropped_image.size, (0, 0, 0))
    return Image.composite(cropped_image, background, cropped_mask), crop_box


def save_temp_image(
    image: Image.Image,
    suffix: str = ".png",
    *,
    directory: str | Path | None = None,
    prefix: str = "tmp_",
) -> str:
    output_dir = Path(directory).expanduser().resolve() if directory else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix=prefix, dir=str(output_dir))
    else:
        handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix=prefix)
    try:
        image.save(handle.name)
        return str(Path(handle.name).resolve())
    finally:
        handle.close()
