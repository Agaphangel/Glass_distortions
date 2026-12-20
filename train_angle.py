"""
Обучение регрессора ракурса кадра (вспомогательный модуль GlassVision).

Модель: ResNet-50 (ImageNet V2) + голова 2048 -> 2 (sin θ, cos θ), выход на единичной окружности.
Вход:   вырезанные зоны искажений 224x224.

ВАЖНО (методика ГОСТ 33003-2014):
  этот регрессор оценивает РАКУРС кадра, когда угол неизвестен (архивные записи, съёмка с рук).
  Он НЕ измеряет угол отсутствия искажений θ*. Величина θ* определяется геометрически:
  по пересечению метрики RMS смещения рисунка с порогом видимости τ (см. infer_video.py).
  На стенде с лимбом/энкодером истинный угол известен, и регрессор валидируется по нему.

Запуск:
  python train_angle.py --train-csv crops_train.csv --train-dir crops/train \
                        --val-csv crops_val.csv --val-dir crops/val --epochs 30
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ANGLE_MIN, ANGLE_MAX = 0.0, 90.0          # рабочий диапазон методики


# ============================== Углы ==============================
def sin_cos_to_angle(pred: torch.Tensor) -> torch.Tensor:
    """[B,2] (sin, cos) -> градусы в диапазоне [0, 360)."""
    deg = torch.atan2(pred[:, 0], pred[:, 1]) * (180.0 / math.pi)
    return torch.remainder(deg, 360.0)


def angular_error_deg(pred_deg, target_deg):
    """Циклическая абсолютная ошибка: 359° и 1° различаются на 2°, а не на 358°."""
    delta = (pred_deg - target_deg + 180.0) % 360.0 - 180.0
    return np.abs(delta)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================== Модель ==============================
class AngleRegressor(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.1):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        self.features = nn.Sequential(*list(backbone.children())[:-1])  # -> [B,2048,1,1]
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2048, 2))
        self.backbone_frozen = False

    # совместимость со старым чекпоинтом, где голова называлась fc
    @property
    def fc(self):
        return self.head[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).flatten(1)
        return F.normalize(self.head(x), p=2, dim=1)

    def set_backbone_trainable(self, trainable: bool) -> None:
        self.backbone_frozen = not trainable
        for p in self.features.parameters():
            p.requires_grad = trainable
        if not trainable:
            self.features.eval()   # иначе BatchNorm продолжит портить running-статистики

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.backbone_frozen:
            self.features.eval()
        return self


# ============================== Аугментации ==============================
def photometric_augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Только фотометрические искажения.

    ЗАПРЕЩЕНЫ отражения, повороты, сдвиги и кроп-джиттер: они меняют знак или
    величину ракурса, то есть портят целевую переменную.
    """
    if rng.random() < 0.5:                                   # яркость/контраст
        img = img * rng.uniform(0.75, 1.25) + rng.uniform(-0.08, 0.08)
    if rng.random() < 0.3:                                   # гамма
        img = np.clip(img, 0, 1) ** rng.uniform(0.8, 1.25)
    if rng.random() < 0.3:                                   # шум сенсора
        img = img + rng.normal(0, rng.uniform(0.005, 0.02), img.shape).astype(np.float32)
    if rng.random() < 0.25:                                  # дефокус/смаз
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.2:                                   # артефакты кодека
        q = int(rng.integers(55, 92))
        ok, enc = cv2.imencode(".jpg", (np.clip(img, 0, 1) * 255).astype(np.uint8),
                               [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
    return np.clip(img, 0.0, 1.0)


# ============================== Датасет ==============================
class AngleDataset(Dataset):
    """CSV: filename,angle_deg. Изображения — кропы зон искажений."""

    def __init__(self, csv_file: str | Path, img_dir: str | Path,
                 img_size: int = 224, augment: bool = False, seed: int = 42):
        import pandas as pd                                  # ленивый импорт: инференсу pandas не нужен

        self.img_dir = Path(img_dir)
        self.img_size = int(img_size)
        self.augment = bool(augment)
        self.seed = seed

        df = pd.read_csv(csv_file)
        missing = {"filename", "angle_deg"} - set(df.columns)
        if missing:
            raise ValueError(f"{csv_file}: нет колонок {sorted(missing)}")
        df = df.dropna(subset=["filename", "angle_deg"]).copy()
        df["angle_deg"] = pd.to_numeric(df["angle_deg"], errors="coerce")
        df = df.dropna(subset=["angle_deg"])

        kept, absent, out_of_range = [], 0, 0
        for _, row in df.iterrows():
            if not (self.img_dir / str(row["filename"])).is_file():
                absent += 1
                continue
            a = float(row["angle_deg"]) % 360.0
            if not (ANGLE_MIN - 5 <= a <= ANGLE_MAX + 5):
                out_of_range += 1
            kept.append((str(row["filename"]), a))
        if not kept:
            raise ValueError(f"{csv_file}: не найдено ни одного пригодного образца в {self.img_dir}")

        self.items = kept
        print(f"[{Path(csv_file).name}] образцов: {len(kept)}; "
              f"пропущено (нет файла): {absent}; вне диапазона 0–90°: {out_of_range}")
        angles = np.array([a for _, a in kept])
        hist, _ = np.histogram(angles, bins=[0, 15, 30, 45, 60, 75, 91])
        if (hist == 0).any():
            print(f"  ⚠ неравномерное покрытие углов по бинам 15°: {hist.tolist()}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        name, angle = self.items[idx]
        path = self.img_dir / name
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Не читается изображение: {path}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0

        if self.augment:
            rng = np.random.default_rng((self.seed * 1_000_003 + idx) % (2**32))
            img = photometric_augment(img, rng)

        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
        rad = torch.tensor(angle * math.pi / 180.0, dtype=torch.float32)
        target = torch.stack([torch.sin(rad), torch.cos(rad)])
        return tensor, target


# ============================== Валидация ==============================
@torch.no_grad()
def evaluate(model, loader, device, criterion) -> dict:
    model.eval()
    loss_sum, n, errors = 0.0, 0, []
    for imgs, targets in loader:
        imgs, targets = imgs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        preds = model(imgs)
        loss_sum += criterion(preds, targets).item() * imgs.size(0)
        n += imgs.size(0)
        err = angular_error_deg(sin_cos_to_angle(preds).cpu().numpy(),
                                sin_cos_to_angle(targets).cpu().numpy())
        errors.extend(err.tolist())
    if n == 0:
        raise ValueError("Валидационная выборка пуста")
    e = np.asarray(errors)
    return {"loss": loss_sum / n, "mae": float(e.mean()), "median": float(np.median(e)),
            "p90": float(np.percentile(e, 90)), "max": float(e.max()),
            "within_5deg": float((e <= 5.0).mean()), "n": n}


# ============================== Обучение ==============================
@dataclass
class Config:
    img_size: int = 224
    freeze_epochs: int = 5
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-4
    angle_range: tuple = (ANGLE_MIN, ANGLE_MAX)
    normalization: str = "imagenet"
    architecture: str = "resnet50+sin_cos"


def make_amp(device: str, enabled: bool):
    """Совместимость с torch>=2.3 и более старыми версиями."""
    use = enabled and device == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use)
        def ctx():
            return torch.amp.autocast("cuda", enabled=use)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use)
        def ctx():
            return torch.cuda.amp.autocast(enabled=use)
    return scaler, ctx


def train(args) -> None:
    seed_everything(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device} · torch {torch.__version__}")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    train_ds = AngleDataset(args.train_csv, args.train_dir, args.img_size, augment=True, seed=args.seed)
    val_ds = AngleDataset(args.val_csv, args.val_dir, args.img_size, augment=False, seed=args.seed)
    workers = args.workers if args.workers is not None else (0 if os.name == "nt" else 2)
    common = dict(num_workers=workers, pin_memory=(device == "cuda"),
                  persistent_workers=workers > 0, drop_last=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, **common)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, **common)

    model = AngleRegressor(pretrained=not args.no_pretrained, dropout=args.dropout).to(device)
    model.set_backbone_trainable(False)

    # MSE по единичным векторам = 2 - 2·cos(Δθ): монотонна по угловой ошибке.
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        [{"params": model.head.parameters(), "lr": args.lr_head},
         {"params": model.features.parameters(), "lr": args.lr_backbone}],
        weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler, amp_ctx = make_amp(device, args.amp)

    cfg = Config(img_size=args.img_size, freeze_epochs=args.freeze_epochs,
                 lr_head=args.lr_head, lr_backbone=args.lr_backbone, weight_decay=args.weight_decay)
    best_mae, best_epoch, stale, history = float("inf"), -1, 0, []

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            print("→ Разморозка backbone (fine-tuning)")
            model.set_backbone_trainable(True)

        model.train()
        running = 0.0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                loss = criterion(model(imgs), targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * imgs.size(0)

        metrics = evaluate(model, val_loader, device, criterion)
        scheduler.step(metrics["mae"])
        lr_now = optimizer.param_groups[0]["lr"]
        record = {"epoch": epoch, "train_loss": running / len(train_ds), **metrics, "lr_head": lr_now}
        history.append(record)
        print(f"Epoch {epoch:02d}/{args.epochs} | train {record['train_loss']:.4f} | "
              f"val {metrics['loss']:.4f} | MAE {metrics['mae']:.2f}° | "
              f"p90 {metrics['p90']:.2f}° | ≤5° {metrics['within_5deg']*100:.0f}% | lr {lr_now:.2e}")

        payload = {"state_dict": model.state_dict(), "config": asdict(cfg),
                   "epoch": epoch, "metrics": metrics,
                   "normalization": {"mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist()}}
        torch.save(payload, out / "angle_model_last.pth")
        if metrics["mae"] < best_mae - 1e-4:
            best_mae, best_epoch, stale = metrics["mae"], epoch, 0
            torch.save(payload, out / "angle_model_best.pth")
            print(f"  ✓ лучшая модель сохранена (MAE = {best_mae:.2f}°)")
        else:
            stale += 1
            if args.patience and stale >= args.patience:
                print(f"Ранняя остановка: MAE не улучшается {stale} эпох")
                break

    (out / "training_log.json").write_text(
        json.dumps({"config": asdict(cfg), "best": {"epoch": best_epoch, "mae": best_mae},
                    "history": history}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nГотово. Лучшая MAE {best_mae:.2f}° (эпоха {best_epoch}). Веса: {out/'angle_model_best.pth'}")
    print("Напоминание: MAE регрессора — метрика вспомогательного модуля, а не точность θ* по ГОСТ.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Обучение регрессора ракурса (ResNet-50, sin/cos)")
    p.add_argument("--train-csv", default="crops_train.csv")
    p.add_argument("--val-csv", default="crops_val.csv")
    p.add_argument("--train-dir", default="crops/train")
    p.add_argument("--val-dir", default="crops/val")
    p.add_argument("--out", default="runs/angle")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--freeze-epochs", type=int, default=5)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=8, help="0 — без ранней остановки")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--device", default=None, choices=[None, "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", help="смешанная точность на CUDA")
    p.add_argument("--no-pretrained", action="store_true")
    return p


if __name__ == "__main__":
    try:
        train(build_parser().parse_args())
    except KeyboardInterrupt:
        sys.exit("\nПрервано пользователем")
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(f"Ошибка: {exc}")