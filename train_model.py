from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
import yaml

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tuning local de YOLOv8 para detectar piletas.")
    parser.add_argument(
        "--data",
        default="datasets/latest/data.yaml",
        help="Ruta al data.yaml exportado por Roboflow en formato YOLOv8.",
    )
    parser.add_argument(
        "--base-model",
        default="yolov8n.pt",
        help="Modelo base para el fine-tuning.",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Cantidad de epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamano de imagen de entrenamiento.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument(
        "--project",
        default="runs/pool_train",
        help="Directorio base donde guardar los runs de entrenamiento.",
    )
    parser.add_argument("--name", default="pool_nano", help="Nombre del experimento.")
    parser.add_argument(
        "--output-model",
        default="models/pool_nano.pt",
        help="Ruta final donde copiar el mejor peso entrenado.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device para entrenamiento, por ejemplo auto, cpu, 0 o 0,1.",
    )
    return parser.parse_args()


def resolve_training_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg

    if torch.cuda.is_available():
        return "0"

    return "cpu"


def ensure_dataset_splits(data_path: Path) -> None:
    train_images = data_path.parent / "train" / "images"
    valid_images = data_path.parent / "valid" / "images"
    test_images = data_path.parent / "test" / "images"

    if valid_images.exists() and any(valid_images.iterdir()):
        return

    if not train_images.exists():
        raise FileNotFoundError(f"No se encontro train/images en {train_images}")

    image_files = sorted([path for path in train_images.iterdir() if path.is_file()])
    if len(image_files) < 10:
        raise ValueError("El dataset es demasiado chico para auto-generar un split de validacion.")

    labels_train = data_path.parent / "train" / "labels"
    labels_valid = data_path.parent / "valid" / "labels"
    labels_test = data_path.parent / "test" / "labels"
    valid_images.mkdir(parents=True, exist_ok=True)
    test_images.mkdir(parents=True, exist_ok=True)
    labels_valid.mkdir(parents=True, exist_ok=True)
    labels_test.mkdir(parents=True, exist_ok=True)

    valid_count = max(1, int(len(image_files) * 0.15))
    test_count = max(1, int(len(image_files) * 0.05))
    valid_selection = image_files[:valid_count]
    test_selection = image_files[valid_count : valid_count + test_count]

    for image_path, target_images, target_labels in (
        *[(path, valid_images, labels_valid) for path in valid_selection],
        *[(path, test_images, labels_test) for path in test_selection],
    ):
        label_path = labels_train / f"{image_path.stem}.txt"
        shutil.move(str(image_path), str(target_images / image_path.name))
        if label_path.exists():
            shutil.move(str(label_path), str(target_labels / label_path.name))

    data_text = data_path.read_text(encoding="utf-8")
    if "val:" not in data_text:
        data_text += "\nval: ../valid/images\n"
    if "test:" not in data_text:
        data_text += "test: ../test/images\n"
    data_path.write_text(data_text, encoding="utf-8")


def normalize_data_yaml(data_path: Path) -> None:
    dataset_root = data_path.parent.resolve()
    data = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}

    data["path"] = str(dataset_root)
    data["train"] = "train/images"
    data["val"] = "valid/images"
    data["test"] = "test/images"

    data_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"No se encontro el data.yaml: {data_path}")

    normalize_data_yaml(data_path)
    ensure_dataset_splits(data_path)

    resolved_device = resolve_training_device(args.device)
    print(f"Usando device de entrenamiento: {resolved_device}")

    model = YOLO(args.base_model)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        device=resolved_device,
        pretrained=True,
    )

    best_path = Path(results.save_dir) / "weights" / "best.pt"
    if not best_path.exists():
        raise FileNotFoundError(f"No se encontro el peso best.pt en {best_path}")

    output_model = Path(args.output_model)
    output_model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, output_model)

    print(f"Modelo entrenado copiado a: {output_model}")


if __name__ == "__main__":
    main()
