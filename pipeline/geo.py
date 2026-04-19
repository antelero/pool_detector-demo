from __future__ import annotations

import math

import mercantile
from shapely.geometry import box as shapely_box

from pipeline.tiles import TILE_SIZE_PX


def bbox_px_a_latlon(
    tile: mercantile.Tile,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[float, float, float, float]:
    bounds = mercantile.xy_bounds(tile)

    meter_por_px_x = (bounds.right - bounds.left) / TILE_SIZE_PX
    meter_por_px_y = (bounds.top - bounds.bottom) / TILE_SIZE_PX

    west_m = bounds.left + x1 * meter_por_px_x
    east_m = bounds.left + x2 * meter_por_px_x
    north_m = bounds.top - y1 * meter_por_px_y
    south_m = bounds.top - y2 * meter_por_px_y

    lon_min, lat_min = mercantile.lnglat(west_m, south_m)
    lon_max, lat_max = mercantile.lnglat(east_m, north_m)

    return lon_min, lat_min, lon_max, lat_max


def deteccion_a_poligono(
    tile: mercantile.Tile,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    conf: float,
) -> dict:
    lon_min, lat_min, lon_max, lat_max = bbox_px_a_latlon(tile, x1, y1, x2, y2)
    return {
        "geometry": shapely_box(lon_min, lat_min, lon_max, lat_max),
        "confidence": conf,
        "lat": (lat_min + lat_max) / 2,
        "lon": (lon_min + lon_max) / 2,
        "area_m2": _area_aproximada_m2(lat_min, lat_max, lon_min, lon_max),
        "tile_x": tile.x,
        "tile_y": tile.y,
        "tile_z": tile.z,
        "bbox_px": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
    }


def _area_aproximada_m2(lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> float:
    lat_c = math.radians((lat_min + lat_max) / 2)
    m_por_grado_lat = 111_320
    m_por_grado_lon = 111_320 * math.cos(lat_c)
    alto = abs(lat_max - lat_min) * m_por_grado_lat
    ancho = abs(lon_max - lon_min) * m_por_grado_lon
    return round(alto * ancho, 1)


def nms_geo(detecciones: list[dict], iou_threshold: float = 0.40) -> list[dict]:
    if not detecciones:
        return []

    ordenadas = sorted(detecciones, key=lambda item: item["confidence"], reverse=True)
    resultado: list[dict] = []

    for candidato in ordenadas:
        es_duplicado = False
        for aprobado in resultado:
            inter = candidato["geometry"].intersection(aprobado["geometry"]).area
            union = candidato["geometry"].union(aprobado["geometry"]).area
            iou = inter / union if union > 0 else 0.0
            if iou > iou_threshold:
                es_duplicado = True
                break
        if not es_duplicado:
            resultado.append(candidato)

    return resultado
