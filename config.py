from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    bbox: dict[str, float]
    tile_zoom: int
    max_tiles: int | None
    model_path: Path
    confidence_threshold: float
    nms_iou_threshold: float
    tile_padding_px: int
    bbox_input_path: Path


def _read_optional_int(name: str) -> int | None:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return None

    value = int(raw_value)
    if value <= 0:
        raise ValueError(f"Invalid {name}: must be greater than zero.")
    return value


def _read_bbox_from_json(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None

    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "norte": float(data["norte"]),
        "sur": float(data["sur"]),
        "este": float(data["este"]),
        "oeste": float(data["oeste"]),
    }


def _read_bbox() -> dict[str, float]:
    bbox_input_path = Path(os.getenv("BBOX_INPUT_PATH", "input/bbox.json"))
    file_bbox = _read_bbox_from_json(bbox_input_path)

    if all(os.getenv(key) for key in ("BBOX_NORTE", "BBOX_SUR", "BBOX_ESTE", "BBOX_OESTE")):
        bbox = {
            "norte": float(os.environ["BBOX_NORTE"]),
            "sur": float(os.environ["BBOX_SUR"]),
            "este": float(os.environ["BBOX_ESTE"]),
            "oeste": float(os.environ["BBOX_OESTE"]),
        }
    elif file_bbox:
        bbox = file_bbox
    else:
        raise ValueError(
            "Missing bbox configuration. Set BBOX_* env vars or provide input/bbox.json."
        )

    if bbox["norte"] <= bbox["sur"]:
        raise ValueError("Invalid bbox: norte must be greater than sur.")
    if bbox["este"] <= bbox["oeste"]:
        raise ValueError("Invalid bbox: este must be greater than oeste.")

    return bbox


def load_settings() -> Settings:
    load_dotenv()

    bbox_input_path = Path(os.getenv("BBOX_INPUT_PATH", "input/bbox.json"))

    return Settings(
        bbox=_read_bbox(),
        tile_zoom=int(os.getenv("TILE_ZOOM", "19")),
        max_tiles=_read_optional_int("MAX_TILES"),
        model_path=Path(os.getenv("MODEL_PATH", "models/pool_nano.pt")),
        confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.40")),
        nms_iou_threshold=float(os.getenv("NMS_IOU_THRESHOLD", "0.40")),
        tile_padding_px=int(os.getenv("TILE_PADDING_PX", "64")),
        bbox_input_path=bbox_input_path,
    )


cfg = load_settings()
