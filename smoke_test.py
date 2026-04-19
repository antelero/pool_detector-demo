from __future__ import annotations

from pathlib import Path

from config import cfg
from pipeline.tiles import descargar_tile, tiles_para_bbox
from pipeline.visualizer import escribir_csv, generar_mapa


def main() -> None:
    print("Pool Detector smoke test")
    print(f"Area configurada: {cfg.bbox}")
    print(f"Zoom configurado: {cfg.tile_zoom}")

    tiles = tiles_para_bbox(**cfg.bbox, zoom=cfg.tile_zoom)
    if not tiles:
        raise RuntimeError("No se pudieron calcular tiles para el bbox configurado.")

    print(f"Tiles calculados: {len(tiles)}")

    cache_dir = Path("cache/tiles")
    primer_tile = tiles[0]
    tile_path = descargar_tile(primer_tile.x, primer_tile.y, primer_tile.z, cache_dir)
    print(f"Primer tile descargado: {tile_path}")

    output_dir = Path("demo_output")
    output_dir.mkdir(exist_ok=True)

    mapa_path = generar_mapa([], cfg.bbox, str(output_dir / "smoke_mapa.html"))
    csv_path = escribir_csv([], str(output_dir / "smoke_resultados.csv"))

    print(f"Smoke mapa generado: {mapa_path}")
    print(f"Smoke csv generado: {csv_path}")
    print("Smoke test OK")


if __name__ == "__main__":
    main()
