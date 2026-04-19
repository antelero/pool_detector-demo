# CLAUDE.md — Pool Detector DEMO
> Demo minimalista para validación técnica del enfoque y presentación gerencial.
> Si la demo funciona → evoluciona al proyecto completo de fiscalización (ver CLAUDE_pool_detector.md).

---

## 0. RESUMEN EJECUTIVO

**Objetivo:** demostrar, en un área chica y conocida, que un pipeline simple puede
detectar piletas sobre imagen satelital y mostrarlas en un mapa interpretable.

**Qué se espera mostrar:**
- que el sistema encuentra candidatos razonables en un barrio conocido
- que esos candidatos se pueden revisar visualmente sobre imagery satelital
- que existe un camino claro para escalar luego a un caso de fiscalización

**Qué no se debe afirmar en esta etapa:**
- que el sistema ya está listo para fiscalización masiva
- que la georreferenciación o el área calculada tienen precisión catastral
- que el resultado reemplaza validación humana o cruce con padrón

**Mensaje sugerido para gerencia:**
> "Tomamos un área conocida, descargamos la imagen satelital disponible, corrimos un
> detector automático y obtuvimos un mapa con piletas candidatas. La demo valida que
> el enfoque funciona; la etapa siguiente es endurecer precisión, trazabilidad y cruce
> catastral para uso operativo."

---

## 1. OBJETIVO DE LA DEMO

**Qué es:** script Python en Docker que recibe un rectángulo de coordenadas,
descarga la imagen satelital del área, corre YOLOv8, y genera un mapa HTML
con las piletas detectadas marcadas.

**Qué NO es:** no cruza con padrón catastral, no tiene base de datos,
no tiene API REST, no procesa municipios enteros. Eso viene después.

**Criterio de éxito para mostrar a gerencia:**
> "Dadas estas coordenadas de un barrio conocido, el sistema encontró X piletas.
> Miramos en Google Maps y están ahí."

**Lectura correcta del resultado:**
- la demo valida factibilidad técnica, no exactitud operativa final
- el mapa sirve para mostrar candidatos detectados, no evidencia tributaria concluyente
- una validación manual breve sobre el área elegida vale más que una confidence promedio

**Output visible para la presentación:**
- Mapa HTML interactivo (folium) con piletas marcadas sobre imagen satelital
- Número de piletas detectadas + validación manual básica sobre un área conocida
- Imagen de ejemplo con bounding boxes dibujados

---

## 2. FLUJO SIMPLIFICADO

```
Input: bbox (lat_norte, lon_oeste, lat_sur, lon_este)
        ↓
[1] Calcular tiles XYZ que cubren el bbox (mercantile)
        ↓
[2] Descargar tiles de Esri World Imagery (sin API key)
        ↓
[3] Correr YOLOv8 sobre cada tile con padding/overlap para reducir cortes en bordes
        ↓
[4] Convertir bboxes píxel → lat/lon (mercantile)
        ↓
[5] NMS geoespacial (eliminar duplicados entre tiles)
        ↓
[6] Generar mapa HTML con folium + imagen de preview
        ↓
Output mínimo demo: demo_output/mapa.html
Output deseable demo: demo_output/preview.jpg  +  demo_output/resultados.csv
```

---

## 3. STACK (minimalista a propósito)

```
Python 3.10
├── ultralytics       # YOLOv8
├── opencv-python-headless
├── Pillow
├── requests          # descarga tiles Esri
├── mercantile        # tiles XYZ ↔ lat/lon
├── shapely           # NMS geoespacial
├── folium            # mapa HTML para presentación
└── python-dotenv     # .env para parámetros
```

Sin geopandas, sin pyproj, sin pandas — se agregan en la versión completa.

---

## 4. ESTRUCTURA DE ARCHIVOS

```
pool_demo/
├── CLAUDE.md
├── Dockerfile          # imagen de desarrollo
├── docker-compose.yml
├── requirements.txt
├── .env                # parámetros (gitignore)
├── .env.example
├── .dockerignore
│
├── demo.py             # entry point — todo el pipeline en un script
├── config.py           # lee variables de entorno
│
├── pipeline/
│   ├── __init__.py
│   ├── tiles.py        # bbox → tiles + descarga Esri
│   ├── detector.py     # wrapper YOLOv8
│   ├── geo.py          # pixel→latlon + NMS geoespacial
│   └── visualizer.py   # mapa folium + preview imagen
│
├── models/
│   └── pool_nano.pt    # weights descargados de Roboflow (gitignore)
│
├── input/
│   └── bbox.json       # área de interés (editar antes de correr)
│
└── demo_output/        # resultados generados (gitignore)
    ├── mapa.html
    ├── preview.jpg
    └── resultados.csv
```

---

## 5. MODELO

### Fuente
Roboflow Universe — buscar "swimming pool satellite" o "pool detection aerial":
```
https://universe.roboflow.com/search?q=swimming+pool+satellite
→ Descargar: YOLOv8 → PyTorch → .pt
→ Guardar en: models/pool_nano.pt
```

### Uso en el código
```python
from ultralytics import YOLO

model = YOLO("models/pool_nano.pt")

results = model.predict(
    source=imagen_path,   # path a imagen o lista de paths
    conf=0.40,            # umbral — bajar a 0.35 si hay muchos falsos negativos
    iou=0.5,              # NMS interno del modelo
    imgsz=640,
    verbose=False
)

# Extraer detecciones
for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()   # píxeles
        conf = float(box.conf[0])
        # → pasar a geo.py para convertir a lat/lon
```

### Si el modelo pre-entrenado falla en la región
Señales de que hay que hacer fine-tuning:
- Muchos falsos positivos (canchas de paddle, lonas azules, autos)
- Precision < 0.65 sobre imágenes del área conocida

Fine-tuning mínimo viable: ~300 imágenes anotadas con Label Studio (gratuito).
**Para la demo esto no es necesario — evaluar después.**

---

## 6. DESCARGA DE IMÁGENES — ESRI WORLD IMAGERY

Sin API key, sin costo, zoom hasta 19. Suficiente para la demo.

**Riesgo importante para la demo:** la fecha de captura y la composición del mosaico
no son homogéneas. En un mismo bbox puede haber diferencias temporales, radiométricas
y de nitidez entre escenas vecinas. Antes de mostrar resultados a gerencia, validar
visualmente que el área elegida tenga imagery reciente y consistente contra una fuente
de referencia externa.

**Wayback de Esri:** sí, existe acceso visual a versiones históricas de World Imagery
y el visor Wayback expone un archivo desde 2014 con export de tiles para uso offline
en el ecosistema ArcGIS. Para este demo no conviene asumirlo como reemplazo directo
del endpoint público de World Imagery: cambia la complejidad operativa, hay límites de
exportación y aplican términos de uso específicos.

```python
import requests
import mercantile
from pathlib import Path

ESRI_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services"
    "/World_Imagery/MapServer/tile/{z}/{y}/{x}"
)

def descargar_tile(x: int, y: int, z: int, dir_cache: Path) -> Path:
    """Descarga un tile Esri y lo guarda en cache. Retorna path local."""
    ruta = dir_cache / str(z) / str(x) / f"{y}.jpg"
    if ruta.exists():
        return ruta                          # cache hit — no re-descarga
    ruta.parent.mkdir(parents=True, exist_ok=True)
    url = ESRI_URL.format(z=z, x=x, y=y)
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    ruta.write_bytes(resp.content)
    return ruta

def tiles_para_bbox(norte: float, sur: float, este: float, oeste: float,
                    zoom: int) -> list:
    """Retorna lista de tiles XYZ que cubren el rectángulo dado."""
    return list(mercantile.tiles(oeste, sur, este, norte, zooms=zoom))
```

**Nota operativa:** los tiles XYZ no incorporan overlap. Si se corre inferencia sobre
cada tile tal como viene, una pileta cerca del borde puede quedar cortada y perderse.
Para la demo, conviene agregar padding u overlap antes de inferir; el NMS geoespacial
entra después para deduplicar.

**Zoom recomendado:** 19 para la demo (tiles de ~76m × 76m, resolución ~30cm/px).
A zoom 18 las piletas tienen < 15px y el modelo pierde precisión.
A zoom 20 se generan 4× más tiles — más lento, útil solo si hay piletas pequeñas.

**Cantidad de tiles aproximada a zoom 19:**
- Barrio pequeño (500m × 500m): ~12 tiles
- Barrio grande (1km × 1km): ~50 tiles
- Zona urbana (3km × 3km): ~450 tiles

---

## 7. CONVERSIÓN PIXEL → LAT/LON

Esta es la parte más crítica y donde más errores ocurren.
Cada tile tiene coordenadas geográficas exactas — `mercantile.bounds()` las da directamente.

**Advertencia:** el cálculo mostrado abajo es una aproximación suficiente para ubicar
marcas sobre el mapa en una demo local. No debe interpretarse como base de precisión
cartográfica fina ni como cálculo robusto de área para fiscalización. Si la demo escala
a una etapa operativa, esta parte debe migrar a una lógica consistente con Web Mercator
o a una proyección local para mediciones.

```python
import mercantile
from shapely.geometry import box as shapely_box

TILE_SIZE_PX = 256   # Esri devuelve tiles de 256×256 px

def bbox_px_a_latlon(tile: mercantile.Tile,
                     x1: float, y1: float,
                     x2: float, y2: float) -> tuple:
    """
    Convierte bounding box en píxeles (dentro de un tile 256×256)
    a coordenadas lat/lon WGS84.

    Retorna (lon_min, lat_min, lon_max, lat_max).
    OJO: eje Y en píxeles está invertido (0 = arriba = norte).
    """
    b = mercantile.bounds(tile)          # west, south, east, north en grados
    
    lon_por_px = (b.east  - b.west)  / TILE_SIZE_PX
    lat_por_px = (b.north - b.south) / TILE_SIZE_PX

    lon_min = b.west  + x1 * lon_por_px
    lon_max = b.west  + x2 * lon_por_px
    lat_max = b.north - y1 * lat_por_px   # y1 pequeño = arriba = norte
    lat_min = b.north - y2 * lat_por_px   # y2 grande  = abajo  = sur

    return lon_min, lat_min, lon_max, lat_max

def deteccion_a_poligono(tile: mercantile.Tile,
                          x1: float, y1: float,
                          x2: float, y2: float,
                          conf: float) -> dict:
    """Retorna dict con polígono Shapely y metadata."""
    lon_min, lat_min, lon_max, lat_max = bbox_px_a_latlon(tile, x1, y1, x2, y2)
    return {
        "geometry":   shapely_box(lon_min, lat_min, lon_max, lat_max),
        "confidence": conf,
        "lat":        (lat_min + lat_max) / 2,
        "lon":        (lon_min + lon_max) / 2,
        "area_m2":    _area_aproximada_m2(lat_min, lat_max, lon_min, lon_max)
    }

def _area_aproximada_m2(lat_min, lat_max, lon_min, lon_max) -> float:
    """Área aproximada en m² (suficiente para la demo, sin pyproj)."""
    import math
    lat_c = math.radians((lat_min + lat_max) / 2)
    m_por_grado_lat = 111_320
    m_por_grado_lon = 111_320 * math.cos(lat_c)
    alto = abs(lat_max - lat_min) * m_por_grado_lat
    ancho = abs(lon_max - lon_min) * m_por_grado_lon
    return round(alto * ancho, 1)
```

---

## 8. NMS GEOESPACIAL

Cuando se introduce overlap o padding para evitar pérdidas en bordes, la misma pileta
puede aparecer en más de un recorte con bboxes levemente distintos. El NMS interno de
YOLO no lo resuelve porque opera por imagen. Hay que hacerlo en espacio geográfico.

```python
def nms_geo(detecciones: list[dict], iou_threshold: float = 0.40) -> list[dict]:
    """
    Elimina detecciones duplicadas usando IoU de polígonos Shapely.
    Conserva la detección con mayor confidence.

    Args:
        detecciones: lista de dicts con claves "geometry" (Shapely) y "confidence"
        iou_threshold: si IoU > umbral, se considera duplicado

    Returns:
        lista filtrada sin duplicados
    """
    if not detecciones:
        return []

    # Ordenar por confidence descendente
    ordenadas = sorted(detecciones, key=lambda d: d["confidence"], reverse=True)
    resultado = []

    for candidato in ordenadas:
        es_duplicado = False
        for aprobado in resultado:
            inter = candidato["geometry"].intersection(aprobado["geometry"]).area
            union = candidato["geometry"].union(aprobado["geometry"]).area
            iou   = inter / union if union > 0 else 0
            if iou > iou_threshold:
                es_duplicado = True
                break
        if not es_duplicado:
            resultado.append(candidato)

    return resultado
```

---

## 9. VISUALIZACIÓN (folium)

```python
import folium

def generar_mapa(detecciones: list[dict], bbox: dict,
                 ruta_output: str = "demo_output/mapa.html") -> str:
    """
    Genera mapa HTML interactivo con piletas detectadas.
    Verde claro = pileta detectada.
    """
    lat_c = (bbox["norte"] + bbox["sur"])  / 2
    lon_c = (bbox["este"]  + bbox["oeste"]) / 2

    m = folium.Map(location=[lat_c, lon_c], zoom_start=17,
                   tiles="Esri.WorldImagery")   # fondo satelital

    # Rectángulo del área de interés
    folium.Rectangle(
        bounds=[[bbox["sur"], bbox["oeste"]], [bbox["norte"], bbox["este"]]],
        color="white", weight=2, fill=False,
        tooltip="Área analizada"
    ).add_to(m)

    # Una marca por pileta detectada
    for d in detecciones:
        folium.CircleMarker(
            location=[d["lat"], d["lon"]],
            radius=8,
            color="#00c853",
            fill=True,
            fill_opacity=0.7,
            tooltip=f"Pileta · conf: {d['confidence']:.0%} · ~{d['area_m2']} m²"
        ).add_to(m)

    # Resumen en esquina
    resumen_html = f"""
    <div style="position:fixed;bottom:20px;left:20px;background:white;
                padding:10px;border-radius:8px;font-family:sans-serif;
                box-shadow:2px 2px 6px rgba(0,0,0,0.3)">
        <b>Piletas detectadas: {len(detecciones)}</b><br>
        Revisar contra referencia visual antes de presentar<br>
        Modelo: YOLOv8 · Fuente: Esri
    </div>
    """ if detecciones else ""
    m.get_root().html.add_child(folium.Element(resumen_html))

    m.save(ruta_output)
    return ruta_output
```

---

## 10. DOCKER — CONTEXTO DE DESARROLLO

La imagen está optimizada para **iterar rápido**, no para producción.
Incluye el código montado como volumen para que los cambios en `.py` se vean
sin reconstruir la imagen.

### `Dockerfile`

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Dependencias del sistema mínimas para Shapely (sin GDAL completo)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgeos-dev \
    && rm -rf /var/lib/apt/lists/*

# Dependencias Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# En dev el código se monta como volumen (no COPY)
# En prod descomentar la siguiente línea:
# COPY . .

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

CMD ["python", "demo.py"]
```

### `docker-compose.yml`

```yaml
version: "3.9"

services:
  pool-demo:
    build: .
    image: pool-demo:dev
    env_file: .env
    volumes:
      # Código montado → cambios en .py visibles sin rebuild
      - .:/app
      # Volúmenes para persistencia
      - ./models:/app/models
      - ./demo_output:/app/demo_output
      # Cache de tiles entre corridas (evita re-descargar)
      - pool_demo_cache:/app/cache
    command: python demo.py

volumes:
  pool_demo_cache:    # named volume — persiste entre corridas
```

### `.env.example`

```bash
# Área de interés (coordenadas WGS84)
# Ejemplo: barrio céntrico de Paraná, Entre Ríos
BBOX_NORTE=-31.720
BBOX_SUR=-31.730
BBOX_ESTE=-60.510
BBOX_OESTE=-60.525

TILE_ZOOM=19
MODEL_PATH=/app/models/pool_nano.pt
CONFIDENCE_THRESHOLD=0.40
NMS_IOU_THRESHOLD=0.40
```

### `.dockerignore`

```
.git
.env
__pycache__
*.pyc
demo_output/
cache/
*.md
```

### Comandos de uso

```bash
# Primera vez
docker compose build

# Correr la demo (lee bbox desde .env)
docker compose run --rm pool-demo

# Ver el mapa generado
open demo_output/mapa.html     # macOS
xdg-open demo_output/mapa.html # Linux

# Cambiar el área sin rebuildar — editar .env y volver a correr
docker compose run --rm pool-demo

# Abrir bash para debug
docker compose run --rm pool-demo bash

# Limpiar cache de tiles (para forzar re-descarga)
docker volume rm pool_demo_pool_demo_cache
```

---

## 11. `demo.py` — ENTRY POINT

```python
#!/usr/bin/env python3
"""
Pool Detector DEMO
Uso: docker compose run --rm pool-demo
El bbox se lee desde variables de entorno (.env)
"""
import os
from pathlib import Path
from tqdm import tqdm
from config import cfg
from pipeline.tiles import tiles_para_bbox, descargar_tile
from pipeline.detector import detectar_en_tile
from pipeline.geo import deteccion_a_poligono, nms_geo
from pipeline.visualizer import generar_mapa

def main():
    print(f"\n🏊 Pool Detector DEMO")
    print(f"   Área: {cfg.BBOX}")
    print(f"   Zoom: {cfg.TILE_ZOOM} | Modelo: {cfg.MODEL_PATH}\n")

    # 1. Calcular tiles del área
    tiles = tiles_para_bbox(**cfg.BBOX, zoom=cfg.TILE_ZOOM)
    print(f"→ {len(tiles)} tiles a procesar")

    # 2. Descargar tiles (con cache)
    cache_dir = Path("cache/tiles")
    rutas = []
    for tile in tqdm(tiles, desc="Descargando tiles"):
        rutas.append((tile, descargar_tile(tile.x, tile.y, tile.z, cache_dir)))

    # 3. Detectar
    detecciones_raw = []
    for tile, ruta in tqdm(rutas, desc="Detectando piletas"):
        for bbox_px, conf in detectar_en_tile(ruta, cfg.MODEL_PATH,
                                               cfg.CONFIDENCE_THRESHOLD):
            det = deteccion_a_poligono(tile, *bbox_px, conf)
            detecciones_raw.append(det)

    print(f"→ {len(detecciones_raw)} detecciones brutas")

    # 4. Eliminar duplicados
    detecciones = nms_geo(detecciones_raw, iou_threshold=cfg.NMS_IOU_THRESHOLD)
    print(f"→ {len(detecciones)} piletas después de NMS\n")

    # 5. Generar output
    Path("demo_output").mkdir(exist_ok=True)
    mapa_path = generar_mapa(detecciones, cfg.BBOX, "demo_output/mapa.html")
    print(f"✓ Mapa generado: {mapa_path}")
    print("→ En esta v1 el entregable mínimo es el mapa HTML; preview y CSV quedan como salida recomendada")
    print(f"✓ Abrí demo_output/mapa.html en el navegador\n")

if __name__ == "__main__":
    main()
```

---

## 12. EVOLUCIÓN A FISCALIZACIÓN COMPLETA

Si la demo funciona bien, el camino al sistema completo es incremental:

| Demo (este proyecto) | Fiscalización completa |
|----------------------|----------------------|
| Script `demo.py` | Pipeline por módulos con `run.py` |
| bbox desde `.env` | Municipio completo (miles de tiles) |
| Sin cruce catastral | `cruce_catastral.py` + padrón municipal |
| Esri (sin key) | Google Static API o ortofoto propia |
| Sin BD | PostgreSQL + historial de corridas |
| CPU solamente | Docker GPU para municipios grandes |
| Output: mapa HTML validado visualmente | Output: GeoJSON + CSV + mapa para inspectores |

Los módulos `tiles.py`, `detector.py`, `geo.py` se reusan conceptualmente,
pero su implementación deberá endurecerse para escala, trazabilidad y exactitud espacial.
Se agregan `cruce_catastral.py` y se amplía `output_writer.py`.

**Traducción ejecutiva de este salto:** la demo responde "se puede detectar".
La etapa siguiente responde "se puede auditar, cruzar y usar en un proceso municipal".

---

## 13. PENDIENTES DEMO

- [ ] Descargar modelo de Roboflow → copiar a `models/pool_nano.pt`
- [ ] Definir bbox de prueba sobre barrio conocido (donde sabemos que hay piletas)
- [ ] Verificar fecha de captura y consistencia visual del mosaico elegido
- [ ] `docker compose build` y primera corrida
- [ ] Evaluar resultado visualmente contra Google Maps
- [ ] Medir una validación manual mínima: verdaderos positivos y falsos positivos observados
- [ ] Ajustar `CONFIDENCE_THRESHOLD` si hay muchos falsos positivos/negativos
- [ ] Preparar slide/captura para presentación gerencial

**Checklist mínima antes de mostrarla:**
- el bbox elegido tiene imagery visualmente consistente
- el mapa muestra varios casos fáciles de verificar a simple vista
- la cantidad reportada se acompaña con una revisión manual corta
- queda explícito que es una demo de detección, no una herramienta fiscal cerrada

---

## 14. USO DE ESTE ARCHIVO

Adjuntalo al inicio de cada sesión. Al terminar actualizá sección 13.

```bash
git add CLAUDE.md && git commit -m "docs: actualizar contexto sesión $(date +%Y-%m-%d)"
```

---
*Versión 1.0 — DEMO | Python 3.10 + YOLOv8 + Docker dev | Abril 2026*