#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from config import cfg
from pipeline.detector import detectar_en_tile
from pipeline.geo import deteccion_a_poligono, nms_geo
from pipeline.tiles import descargar_tile, tiles_para_bbox
from pipeline.visualizer import escribir_csv, generar_mapa, generar_preview


def main() -> None:
    print("\nPool Detector DEMO")
    print(f"   Area: {cfg.bbox}")
    print(f"   Zoom: {cfg.tile_zoom} | Modelo: {cfg.model_path}")
    print(f"   Max tiles: {cfg.max_tiles if cfg.max_tiles is not None else 'sin limite'}\n")

    if not cfg.model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {cfg.model_path}. Copy the YOLO weights before running the demo."
        )

    tiles = tiles_para_bbox(**cfg.bbox, zoom=cfg.tile_zoom)
    total_tiles = len(tiles)
    if cfg.max_tiles is not None:
        tiles = tiles[: cfg.max_tiles]
        print(f"-> {len(tiles)} de {total_tiles} tiles a procesar (modo rapido)")
    else:
        print(f"-> {len(tiles)} tiles a procesar")

    cache_dir = Path("cache/tiles")
    rutas: list[tuple[object, Path]] = []
    for tile in tqdm(tiles, desc="Descargando tiles"):
        rutas.append((tile, descargar_tile(tile.x, tile.y, tile.z, cache_dir)))

    detecciones_raw: list[dict] = []
    for tile, _ in tqdm(rutas, desc="Detectando piletas"):
        detecciones_tile = detectar_en_tile(
            tile=tile,
            cache_dir=cache_dir,
            model_path=cfg.model_path,
            confidence_threshold=cfg.confidence_threshold,
            padding_px=cfg.tile_padding_px,
        )
        for bbox_px, conf in detecciones_tile:
            detecciones_raw.append(deteccion_a_poligono(tile, *bbox_px, conf))

    print(f"-> {len(detecciones_raw)} detecciones brutas")

    detecciones = nms_geo(detecciones_raw, iou_threshold=cfg.nms_iou_threshold)
    print(f"-> {len(detecciones)} piletas despues de NMS\n")

    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)

    mapa_path = generar_mapa(detecciones, cfg.bbox, str(output_dir / "mapa.html"))
    preview_path = generar_preview(
        detecciones,
        cfg.bbox,
        cfg.tile_zoom,
        cache_dir,
        str(output_dir / "preview.jpg"),
        tiles=tiles,
    )
    csv_path = escribir_csv(detecciones, str(output_dir / "resultados.csv"))

    print(f"OK Mapa generado: {mapa_path}")
    print(f"OK Preview generado: {preview_path}")
    print(f"OK CSV generado: {csv_path}")
    print("-> Revisar el mapa y contrastar visualmente antes de presentar.\n")


if __name__ == "__main__":
    main()