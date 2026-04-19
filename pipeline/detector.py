from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import mercantile
from ultralytics import YOLO

from pipeline.tiles import TILE_SIZE_PX, construir_contexto_tile


@lru_cache(maxsize=2)
def _get_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def detectar_en_tile(
    tile: mercantile.Tile,
    cache_dir: Path,
    model_path: Path,
    confidence_threshold: float,
    padding_px: int,
    imgsz: int = 640,
) -> list[tuple[tuple[float, float, float, float], float]]:
    context_image, (offset_x, offset_y) = construir_contexto_tile(tile, cache_dir, padding_px)
    model = _get_model(str(model_path))
    results = model.predict(
        source=context_image,
        conf=confidence_threshold,
        iou=0.5,
        imgsz=imgsz,
        verbose=False,
    )

    detecciones: list[tuple[tuple[float, float, float, float], float]] = []
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            clipped = _clip_to_tile(x1, y1, x2, y2, offset_x, offset_y)
            if clipped is None:
                continue
            detecciones.append((clipped, float(box.conf[0])))

    return detecciones


def _clip_to_tile(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    offset_x: int,
    offset_y: int,
) -> tuple[float, float, float, float] | None:
    local_x1 = max(0.0, x1 - offset_x)
    local_y1 = max(0.0, y1 - offset_y)
    local_x2 = min(float(TILE_SIZE_PX), x2 - offset_x)
    local_y2 = min(float(TILE_SIZE_PX), y2 - offset_y)

    if local_x2 <= local_x1 or local_y2 <= local_y1:
        return None

    return local_x1, local_y1, local_x2, local_y2
