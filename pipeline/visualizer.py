from __future__ import annotations

import csv
from pathlib import Path

import folium
import mercantile
from PIL import Image, ImageDraw

from pipeline.tiles import TILE_SIZE_PX, cargar_tile, descargar_tile, tiles_para_bbox

ESRI_TILES = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
ESRI_ATTR = "Tiles &copy; Esri"
DETECTION_BORDER_COLOR = "#ffb703"
DETECTION_FILL_COLOR = "#ffd166"


def generar_mapa(detecciones: list[dict], bbox: dict, ruta_output: str = "demo_output/mapa.html") -> str:
    lat_c = (bbox["norte"] + bbox["sur"]) / 2
    lon_c = (bbox["este"] + bbox["oeste"]) / 2

    m = folium.Map(location=[lat_c, lon_c], zoom_start=17, tiles=None)
    folium.TileLayer(tiles=ESRI_TILES, attr=ESRI_ATTR, name="Esri World Imagery").add_to(m)

    area_layer = folium.FeatureGroup(name="Area analizada", show=True)
    detections_layer = folium.FeatureGroup(name="Piletas detectadas", show=True)

    folium.Rectangle(
        bounds=[[bbox["sur"], bbox["oeste"]], [bbox["norte"], bbox["este"]]],
        color="white",
        weight=2,
        fill=False,
        tooltip="Area analizada",
    ).add_to(area_layer)

    for detection in detecciones:
        lon_min, lat_min, lon_max, lat_max = detection["geometry"].bounds
        folium.Rectangle(
            bounds=[[lat_min, lon_min], [lat_max, lon_max]],
            color=DETECTION_BORDER_COLOR,
            weight=3,
            fill=True,
            fill_color=DETECTION_FILL_COLOR,
            fill_opacity=0.08,
            tooltip=(
                f"Pileta · conf: {detection['confidence']:.0%} "
                f"· ~{detection['area_m2']} m2"
            ),
        ).add_to(detections_layer)

    area_layer.add_to(m)
    detections_layer.add_to(m)

    if detecciones:
        resumen_html = f"""
        <div style="position:fixed;bottom:20px;left:20px;background:white;
                    padding:10px;border-radius:8px;font-family:sans-serif;
                    box-shadow:2px 2px 6px rgba(0,0,0,0.3)">
            <b>Piletas detectadas: {len(detecciones)}</b><br>
            Revisar contra referencia visual antes de presentar<br>
            Modelo: YOLOv8 · Fuente: Esri
        </div>
        """
        m.get_root().html.add_child(folium.Element(resumen_html))

    folium.LayerControl().add_to(m)
    m.save(ruta_output)
    return ruta_output


def escribir_csv(detecciones: list[dict], ruta_output: str = "demo_output/resultados.csv") -> str:
    output_path = Path(ruta_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "lat",
                "lon",
                "confidence",
                "area_m2",
                "tile_x",
                "tile_y",
                "tile_z",
                "bbox_px",
            ],
        )
        writer.writeheader()
        for detection in detecciones:
            writer.writerow(
                {
                    "lat": round(detection["lat"], 8),
                    "lon": round(detection["lon"], 8),
                    "confidence": round(detection["confidence"], 4),
                    "area_m2": detection["area_m2"],
                    "tile_x": detection["tile_x"],
                    "tile_y": detection["tile_y"],
                    "tile_z": detection["tile_z"],
                    "bbox_px": detection["bbox_px"],
                }
            )

    return str(output_path)


def generar_preview(
    detecciones: list[dict],
    bbox: dict,
    zoom: int,
    cache_dir: Path,
    ruta_output: str = "demo_output/preview.jpg",
    tiles: list[mercantile.Tile] | None = None,
) -> str:
    tiles_to_render = tiles or tiles_para_bbox(**bbox, zoom=zoom)
    if not tiles_to_render:
        raise ValueError("No tiles found for preview generation.")

    xs = sorted({tile.x for tile in tiles_to_render})
    ys = sorted({tile.y for tile in tiles_to_render})
    canvas = Image.new("RGB", (len(xs) * TILE_SIZE_PX, len(ys) * TILE_SIZE_PX))
    x_index = {value: index for index, value in enumerate(xs)}
    y_index = {value: index for index, value in enumerate(ys)}

    for tile in tiles_to_render:
        path = descargar_tile(tile.x, tile.y, tile.z, cache_dir)
        image = cargar_tile(path)
        canvas.paste(image, (x_index[tile.x] * TILE_SIZE_PX, y_index[tile.y] * TILE_SIZE_PX))

    draw = ImageDraw.Draw(canvas)
    for detection in detecciones:
        x1, y1, x2, y2 = detection["bbox_px"]
        if detection["tile_x"] not in x_index or detection["tile_y"] not in y_index:
            continue
        tile_x = x_index[detection["tile_x"]] * TILE_SIZE_PX
        tile_y = y_index[detection["tile_y"]] * TILE_SIZE_PX
        draw.rectangle(
            [tile_x + x1, tile_y + y1, tile_x + x2, tile_y + y2],
            outline=(0, 255, 0),
            width=3,
        )

    output_path = Path(ruta_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="JPEG", quality=92)
    return str(output_path)
