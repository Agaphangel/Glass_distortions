"""
Обучение детектора зон оптических искажений (YOLOv8n).

Датасет: YOLO-формат (images/ + labels/ + data.yaml).
Классы задаются в data.yaml; кропы найденных зон затем используются
для обучения регрессора ракурса (train_angle.py).

Ключевое отличие от «обычного» обучения детектора:
геометрические аугментации (мозаика, повороты, отражения, сдвиг перспективы)
разрушают растр контрольного экрана и делают кадр физически недостоверным,
поэтому они отключены. Разрешены только фотометрические и лёгкие масштабные.

Запуск:
  python train_detector.py --data dataset/data.yaml --epochs 50 --batch 8
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml


def validate_dataset(data_yaml: Path) -> dict:
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Не найден {data_yaml}. Шаблон:\n"
            "  path: ../dataset\n  train: images/train\n  val: images/val\n"
            "  names:\n    0: distortion\n    1: local_defect\n")
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    if "names" not in cfg:
        raise ValueError(f"{data_yaml}: не задан список классов 'names'")
    names = cfg["names"]
    n_cls = len(names) if isinstance(names, (list, dict)) else int(cfg.get("nc", 0))
    if n_cls == 0:
        raise ValueError(f"{data_yaml}: пустой список классов")

    root = (data_yaml.parent / cfg.get("path", ".")).resolve()
    for split in ("train", "val"):
        if split not in cfg:
            raise ValueError(f"{data_yaml}: не задан путь '{split}'")
        images = (root / cfg[split]).resolve()
        if not images.exists():
            raise FileNotFoundError(f"{data_yaml}: путь {split} не существует: {images}")
        labels = Path(str(images).replace(f"{Path.sep}images{Path.sep}", f"{Path.sep}labels{Path.sep}"))
        n_img = len([p for p in images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
        n_lbl = len(list(labels.rglob("*.txt"))) if labels.exists() else 0
        print(f"  {split}: изображений {n_img}, файлов разметки {n_lbl}")
        if n_img == 0:
            raise ValueError(f"{split}: нет изображений в {images}")
        if n_lbl == 0:
            print(f"  ⚠ {split}: разметка не найдена в {labels} — обучение бессмысленно")
    cfg["_nc"] = n_cls
    return cfg


def main(args) -> None:
    try:
        from ultralytics import YOLO
        import ultralytics
    except ImportError:
        sys.exit("Не установлен ultralytics:  pip install ultralytics")
    print(f"ultralytics {ultralytics.__version__}")

    data_yaml = Path(args.data).resolve()
    cfg = validate_dataset(data_yaml)
    print(f"Классов: {cfg['_nc']} · {cfg['names']}")

    model = YOLO(args.model)
    train_results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=0.01,
        momentum=0.937,
        weight_decay=5e-4,
        warmup_epochs=3.0,
        seed=args.seed,
        deterministic=True,
        workers=args.workers,
        device=args.device,
        cache=False,
        plots=True,
        val=True,
        # --- аугментации: геометрию растра не трогаем ---
        hsv_h=0.010, hsv_s=0.40, hsv_v=0.35,   # цвет/яркость (имитация освещённости)
        degrees=0.0, shear=0.0, perspective=0.0,
        flipud=0.0, fliplr=0.0,                # отражение меняет знак ракурса
        translate=0.05, scale=0.20,
        mosaic=0.0, mixup=0.0, copy_paste=0.0, # мозаика склеивает несуществующий экран
        erasing=0.0,
    )

    metrics = model.val(data=str(data_yaml), split="val", imgsz=args.imgsz,
                        batch=args.batch, plots=True, device=args.device)
    summary = {
        "dataset": str(data_yaml),
        "classes": cfg["names"],
        "base_model": args.model,
        "epochs_requested": args.epochs,
        "imgsz": args.imgsz,
        "val": {
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
        },
        "note": ("Метрики получены на собственном val-разделе. Показатели базовой модели "
                 "на COCO к проекту не относятся и в отчёт не подставляются."),
    }

    save_dir = Path(getattr(train_results, "save_dir", Path(args.project) / args.name))
    best = save_dir / "weights" / "best.pt"
    (save_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Результаты на val ===")
    print(f"mAP@0.5      : {summary['val']['mAP50']:.4f}")
    print(f"mAP@0.5:0.95 : {summary['val']['mAP50_95']:.4f}")
    print(f"Precision    : {summary['val']['precision']:.4f}")
    print(f"Recall       : {summary['val']['recall']:.4f}")
    print(f"\nЛучшие веса: {best}")
    print(f"Сводка:      {save_dir / 'metrics_summary.json'}")

    if args.copy_to:
        dst = Path(args.copy_to); dst.parent.mkdir(parents=True, exist_ok=True)
        if best.is_file():
            shutil.copy2(best, dst)
            print(f"Скопировано в {dst}")
        else:
            print("⚠ best.pt не найден — копирование пропущено")

    if args.export:
        path = model.export(format=args.export, imgsz=args.imgsz, device=args.device)
        print(f"Экспорт: {path}")

    if summary["val"]["mAP50"] < args.target_map:
        print(f"⚠ mAP@0.5 ниже целевого {args.target_map:.2f}: добавьте данных по редким "
              f"классам и углам, проверьте качество разметки. В отчёте указывайте фактическое значение.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Обучение детектора искажений YOLOv8n")
    p.add_argument("--data", default="dataset/data.yaml")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--optimizer", default="SGD", choices=["SGD", "Adam", "AdamW", "auto"])
    p.add_argument("--lr0", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None, help="например 0 или cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--project", default="glass_mvp")
    p.add_argument("--name", default="detector_v1")
    p.add_argument("--target-map", type=float, default=0.60, help="целевой mAP@0.5 проекта")
    p.add_argument("--copy-to", default=None, help="скопировать best.pt по этому пути")
    p.add_argument("--export", default=None, choices=[None, "onnx", "torchscript"])
    return p


if __name__ == "__main__":
    try:
        main(build_parser().parse_args())
    except KeyboardInterrupt:
        sys.exit("\nПрервано пользователем")
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"Ошибка: {exc}")