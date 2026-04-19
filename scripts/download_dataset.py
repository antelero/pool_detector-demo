from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import pillow_heif

if not hasattr(pillow_heif, "register_avif_opener"):
    pillow_heif.register_avif_opener = pillow_heif.register_heif_opener

from roboflow import Roboflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Descarga un dataset de Roboflow en formato YOLOv8.")
    parser.add_argument("--workspace", required=True, help="Slug del workspace de Roboflow.")
    parser.add_argument("--project", required=True, help="Slug del proyecto en Roboflow.")
    parser.add_argument("--version", required=True, type=int, help="Version del dataset.")
    parser.add_argument(
        "--output-dir",
        default="datasets",
        help="Directorio base donde guardar el dataset descargado.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key de Roboflow. Si no se informa, usa ROBOFLOW_API_KEY.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = args.api_key or os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        raise ValueError("Missing Roboflow API key. Set ROBOFLOW_API_KEY or pass --api-key.")

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(args.workspace).project(args.project)
    version = project.version(args.version)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = output_dir / f"{args.project}-v{args.version}"

    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    latest_dir = output_dir / "latest"
    if latest_dir.exists() or latest_dir.is_symlink():
        if latest_dir.is_symlink() or latest_dir.is_file():
            latest_dir.unlink()
        else:
            shutil.rmtree(latest_dir)

    dataset = version.download(model_format="yolov8", location=str(dataset_dir))
    dataset_path = Path(dataset.location)

    print(f"Dataset descargado en: {dataset_path}")

    shutil.copytree(dataset_path, latest_dir)
    print(f"Copia canonical creada en: {latest_dir}")


if __name__ == "__main__":
    main()
