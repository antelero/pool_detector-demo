# Pool Detector Demo

Demo minimalista para detectar piletas sobre imagery satelital, generar un mapa HTML y exportar resultados básicos para revisión visual.

Estado actual del repo:

- modelo entrenado esperado en [models](models) con nombre pool_nano.pt
- bbox de trabajo actual orientado a Sauce Montrull, Entre Rios
- visualización con bounding boxes georreferenciadas sobre mapa satelital
- control de capas para prender y apagar detecciones durante la revisión visual

## Qué hace

- recibe un bbox de interés
- descarga tiles de Esri World Imagery
- corre un modelo YOLOv8 sobre cada tile con contexto adicional para reducir cortes en bordes
- deduplica detecciones por superposición geográfica
- genera un mapa HTML con capas, un preview JPG y un CSV

## Estructura

- [demo.py](demo.py): entry point de la demo
- [config.py](config.py): carga variables de entorno y bbox
- [pipeline/tiles.py](pipeline/tiles.py): tiles XYZ, descarga y armado de contexto
- [pipeline/detector.py](pipeline/detector.py): inferencia YOLO
- [pipeline/geo.py](pipeline/geo.py): conversión pixel a coordenadas y NMS geoespacial
- [pipeline/visualizer.py](pipeline/visualizer.py): mapa HTML, preview y CSV
- [Dockerfile](Dockerfile): imagen Docker de ejecución
- [docker-compose.yml](docker-compose.yml): servicio local del demo

## Requisitos

- Docker Desktop o Docker Engine con Compose
- un archivo de pesos YOLOv8 en [models](models) llamado pool_nano.pt

## Opcion 2: entrenar tu propio modelo

Si no conseguís un `.pt` descargable desde Roboflow Universe, podés entrenar uno localmente a partir de un dataset público exportado en formato YOLOv8.

### Estado real de Roboflow Universe

- las páginas públicas del dataset muestran links de export por formato
- la descarga directa por URL pública devuelve `403` desde script sin credenciales
- la vía práctica es usar un export manual desde navegador o descargar con API key usando Roboflow SDK

### Datasets candidatos

- Sapienza pool detection: 980 imágenes, clase `pool`
	[pool-detection-4ltyx](https://universe.roboflow.com/sapienza-3h09g/pool-detection-4ltyx)
- Abdallash pool-detection-aerial: 289 imágenes, clase `pool`
	[pool-detection-aerial-g40zr](https://universe.roboflow.com/abdallash/pool-detection-aerial-g40zr)

### Descargar con Roboflow SDK

Si tenés `ROBOFLOW_API_KEY`, podés descargar el dataset en formato YOLOv8 con el script [scripts/download_dataset.py](scripts/download_dataset.py).

Ejemplo con Sapienza:

```powershell
docker compose run --rm pool-demo python scripts/download_dataset.py --workspace sapienza-3h09g --project pool-detection-4ltyx --version 1
```

Ejemplo con Abdallash:

```powershell
docker compose run --rm pool-demo python scripts/download_dataset.py --workspace abdallash --project pool-detection-aerial-g40zr --version 1
```

El dataset queda bajo [datasets](datasets) y además se crea un alias en `datasets/latest`.

### Si no tenés API key

Alternativa manual:

1. Abrir la página del dataset en el navegador.
2. Elegir export `YOLOv8`.
3. Descargar el zip desde la interfaz web.
4. Descomprimirlo en `datasets/latest`.

### Entrenar el modelo localmente

Con el dataset ya disponible, podés correr el fine-tuning usando [train_model.py](train_model.py):

```powershell
docker compose run --rm pool-demo python train_model.py --data datasets/latest/data.yaml --epochs 40 --imgsz 640 --batch 8
```

Por defecto el script usa `--device auto`: si Docker ve una GPU NVIDIA, entrena en `0`; si no, cae a `cpu`.

Para forzarlo explícitamente:

```powershell
docker compose run --rm pool-demo python train_model.py --data datasets/latest/data.yaml --epochs 40 --imgsz 640 --batch 8 --device 0
```

## Entrenar con GPU NVIDIA

Si tu notebook tiene una GeForce GTX, podés usarla siempre que Docker la vea dentro del contenedor.

En Windows normalmente necesitás:

- driver NVIDIA actualizado
- Docker Desktop con backend WSL2
- soporte de GPU habilitado en Docker Desktop

Chequeo rápido dentro del contenedor:

```powershell
docker compose run --rm pool-demo python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

Si devuelve `True`, podés entrenar con `--device 0` o dejar `--device auto`.

Salida esperada:

- runs/pool_train/.../weights/best.pt
- models/pool_nano.pt

El script intenta auto-generar `valid` y `test` si el dataset exportado viene solo con `train`.

## Preparación local

1. Copiar el archivo de ejemplo de entorno.
2. Revisar y ajustar el bbox si hace falta.
3. Copiar el modelo YOLO a [models](models) con nombre pool_nano.pt.

En Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Si querés arrancar desde un ejemplo ya orientado a Parana, Entre Rios:

```powershell
Copy-Item .env.parana.example .env
```

Hoy ese ejemplo quedó apuntando a Sauce Montrull para la prueba actual.

## Variables de entorno

El proyecto toma por defecto estos parámetros desde [.env.example](.env.example):

- BBOX_NORTE
- BBOX_SUR
- BBOX_ESTE
- BBOX_OESTE
- ROBOFLOW_API_KEY
- TILE_ZOOM
- MAX_TILES
- MODEL_PATH
- CONFIDENCE_THRESHOLD
- NMS_IOU_THRESHOLD
- TILE_PADDING_PX
- BBOX_INPUT_PATH

Si definís BBOX_NORTE, BBOX_SUR, BBOX_ESTE y BBOX_OESTE en .env, esos valores tienen prioridad sobre [input/bbox.json](input/bbox.json).

Si definís MAX_TILES, la demo procesa solo los primeros N tiles del bbox. Es util para iterar rapido sin esperar una corrida completa.

Si vas a usar [scripts/download_dataset.py](scripts/download_dataset.py), cargá `ROBOFLOW_API_KEY` en `.env`.

Valores de referencia hoy en el repo:

- [.env](.env): Sauce Montrull, threshold `0.30`
- [.env.example](.env.example): ejemplo base anterior de Parana, threshold `0.30`
- [.env.parana.example](.env.parana.example): ejemplo actualmente movido a Sauce Montrull, threshold `0.30`

## Correr con Docker local

Construcción de imagen:

```powershell
docker compose build
```

Ejecución:

```powershell
docker compose run --rm pool-demo
```

Modo rápido para iterar con pocos tiles:

```powershell
$env:MAX_TILES=12
docker compose run --rm pool-demo
```

O dejándolo persistido en .env:

```text
MAX_TILES=12
```

## Smoke test del contenedor

Si querés validar que la imagen, las dependencias, la configuración y la descarga base de tiles funcionan sin depender del modelo YOLO, podés correr:

```powershell
docker compose run --rm pool-demo-smoke
```

Ese smoke test:

- carga la configuración
- calcula tiles para el bbox
- descarga un tile real de Esri
- genera un HTML y un CSV vacíos de prueba en [demo_output](demo_output)

No requiere [models](models) ni pool_nano.pt.

## Salidas esperadas

La corrida genera archivos en [demo_output](demo_output):

- mapa.html: mapa interactivo para revisión visual
- preview.jpg: mosaico simple con bounding boxes dibujados
- resultados.csv: tabla básica con lat, lon, confidence, área aproximada y tile de origen

Si usás MAX_TILES, el preview y el CSV reflejan solo el subconjunto procesado en esa corrida.

El umbral actual configurado en los archivos de entorno quedó en `0.30`, más permisivo para explorar candidatos en Sauce Montrull. Si aparecen muchos falsos positivos, conviene subirlo hacia `0.40` o `0.50`.

El mapa hoy muestra:

- una capa base satelital de Esri
- una capa `Area analizada`
- una capa `Piletas detectadas`

Las detecciones ya no se dibujan como puntos: se muestran como bounding boxes georreferenciadas con borde visible y relleno suave. Desde el control de capas podés apagar `Piletas detectadas` para contrastar visualmente contra la imagen base.

Para abrir el mapa en Windows:

```powershell
start demo_output\mapa.html
```

## Flujo de uso recomendado

1. Elegir un barrio chico y conocido.
2. Validar que la imagery sea reciente y consistente.
3. Correr la demo.
4. Revisar visualmente el mapa apagando y prendiendo la capa `Piletas detectadas`.
5. Contrastar una muestra contra una referencia externa antes de presentar.

## Notas importantes

- El modelo no se versiona en git. Tenés que colocarlo manualmente en [models](models).
- La georreferenciación y el área calculada son suficientes para demo visual, no para uso catastral.
- La calidad del resultado depende fuerte de la calidad y fecha de la imagery disponible.
- El proyecto está preparado para correr dentro de Docker; no hace falta instalar dependencias Python en el host.

## Troubleshooting rápido

Si falla por modelo faltante:

- verificar que exista [models](models) y que el archivo sea models/pool_nano.pt

Si querés validar solo el contenedor antes de conseguir el modelo:

- correr docker compose run --rm pool-demo-smoke

Si querés forzar redescarga de tiles:

```powershell
docker volume rm pool_detector-demo_pool_demo_cache
```

Si querés cambiar el área sin rebuild:

- editar .env o [input/bbox.json](input/bbox.json)
- volver a correr docker compose run --rm pool-demo

Si querés volver a una zona distinta:

- cambiar `BBOX_NORTE`, `BBOX_SUR`, `BBOX_ESTE` y `BBOX_OESTE`
- mantener `TILE_ZOOM=19` y `TILE_PADDING_PX=64` salvo que tengas una razón clara para moverlos
- ajustar `CONFIDENCE_THRESHOLD` según ruido observado en la nueva zona
