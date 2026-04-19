from __future__ import annotations

from io import BytesIO
from pathlib import Path

import mercantile
import requests
from PIL import Image

ESRI_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services"
    "/World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
TILE_SIZE_PX = 256
REQUEST_TIMEOUT = 20


def tiles_para_bbox(norte: float, sur: float, este: float, oeste: float, zoom: int) -> list[mercantile.Tile]:
    return list(mercantile.tiles(oeste, sur, este, norte, zooms=zoom))


def descargar_tile(x: int, y: int, z: int, dir_cache: Path) -> Path:
    ruta = dir_cache / str(z) / str(x) / f"{y}.jpg"
    if ruta.exists():
        return ruta

    ruta.parent.mkdir(parents=True, exist_ok=True)
    url = ESRI_URL.format(z=z, x=x, y=y)
    response = requests.get(
        url,
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": "pool-detector-demo/1.0"},
    )
    response.raise_for_status()
    ruta.write_bytes(response.content)
    return ruta


def cargar_tile(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def construir_contexto_tile(tile: mercantile.Tile, cache_dir: Path, padding_px: int) -> tuple[Image.Image, tuple[int, int]]:
    context = Image.new("RGB", (TILE_SIZE_PX * 3, TILE_SIZE_PX * 3))

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            neighbor = mercantile.Tile(x=tile.x + dx, y=tile.y + dy, z=tile.z)
            try:
                tile_path = descargar_tile(neighbor.x, neighbor.y, neighbor.z, cache_dir)
                image = cargar_tile(tile_path)
            except requests.RequestException:
                image = Image.new("RGB", (TILE_SIZE_PX, TILE_SIZE_PX), color=(0, 0, 0))

            context.paste(image, ((dx + 1) * TILE_SIZE_PX, (dy + 1) * TILE_SIZE_PX))

    left = TILE_SIZE_PX - padding_px
    upper = TILE_SIZE_PX - padding_px
    right = (TILE_SIZE_PX * 2) + padding_px
    lower = (TILE_SIZE_PX * 2) + padding_px
    crop = context.crop((left, upper, right, lower))
    return crop, (padding_px, padding_px)


def cargar_bytes_jpeg(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()
