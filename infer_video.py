"""
Испытание по ГОСТ 33003-2014: видеозапись поворота образца -> протокол.

Основной результат — геометрический:
  эталонный кадр (θ = 90°) -> плотное поле смещений u(x,y) (Фарнебак)
  -> RMS вне маски локальных пороков -> граничный угол θ* по пересечению с τ
  -> вердикт по нормативу выбранного изделия.

Нейросетевой слой (YOLOv8n + ResNet-50) — вспомогательный: локализация зон
и оценка ракурса, когда угол кадра неизвестен. Он НЕ подменяет θ*.

Режимы:
  geometry — только OpenCV (работает без обученных весов)
  models   — только нейросети (оценка ракурса, не протокол ГОСТ)
  hybrid   — оба слоя (по умолчанию, если веса найдены)

Примеры:
  python infer_video.py --video sweep.mp4 --theta-start 90 --theta-end 20 --product m0thin
  python infer_video.py --video sweep.mp4 --angles-csv encoder.csv --save-video out.mp4
  python infer_video.py --video sweep.mp4 --mode geometry --no-display
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

REF_WIDTH = 720                 # эталонный растр: 720 px на 1000 мм экрана
SCREEN_MM = 1000.0
PX_PER_MM = REF_WIDTH / SCREEN_MM
TAU_PX_DEFAULT = 2.0            # принято в проекте (≈2.8 мм); подлежит калибровке
LOCAL_DEFECT_LIMIT = 0.05       # принято в проекте: порок < 5 % кадра — локальный

NORMS = {
    "m0thin":  {"label": "М0/М1, толщина < 3 мм",  "screen": "зебра", "op": ">=", "val": 45.0, "gost": "ГОСТ 111-2014"},
    "m0thick": {"label": "М0/М1, толщина ≥ 3 мм",  "screen": "зебра", "op": ">=", "val": 50.0, "gost": "ГОСТ 111-2014"},
    "m4":      {"label": "Листовое стекло, марка М4", "screen": "кирпичная стена", "op": ">=", "val": 45.0, "gost": "ГОСТ 111-2014"},
    "triplex": {"label": "Триплекс / стеклопакет", "screen": "кирпичная стена", "op": "<=", "val": 30.0,
                "gost": "ГОСТ 30826-2014 / ГОСТ 24866-2014"},
}


@dataclass
class FrameResult:
    index: int
    theta: float | None
    rms_px: float
    rms_mm: float
    defect_area: float
    masked: bool
    angle_source: str
    zones: list = field(default_factory=list)
    model_angle: float | None = None


# ============================ Геометрическое ядро ============================
def to_reference(bgr: np.ndarray) -> np.ndarray:
    """Приведение к эталонному растру 0.72 px/мм + выравнивание контраста."""
    h, w = bgr.shape[:2]
    scale = REF_WIDTH / float(w)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (REF_WIDTH, max(2, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def dense_flow(ref_gray: np.ndarray, cur_gray: np.ndarray) -> np.ndarray:
    if ref_gray.shape != cur_gray.shape:
        cur_gray = cv2.resize(cur_gray, (ref_gray.shape[1], ref_gray.shape[0]), interpolation=cv2.INTER_AREA)
    return cv2.calcOpticalFlowFarneback(ref_gray, cur_gray, None,
                                        pyr_scale=0.5, levels=3, winsize=15,
                                        iterations=3, poly_n=5, poly_sigma=1.2, flags=0)


def local_defect_mask(mag: np.ndarray, tau: float) -> tuple[np.ndarray, float]:
    """Локальные пороки: аномально большие смещения в компактной области."""
    thr = max(3.0 * float(np.median(mag)), 3.0 * tau)
    raw = (mag > thr).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)
    if raw.sum() == 0:
        return np.zeros_like(raw, dtype=bool), 0.0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    total = raw.size
    keep = np.zeros_like(raw, dtype=bool)
    for lbl in range(1, count):
        area = stats[lbl, cv2.CC_STAT_AREA] / total
        if area < LOCAL_DEFECT_LIMIT:
            keep |= labels == lbl
    return keep, float(keep.sum()) / total


def rms_distortion(flow: np.ndarray, tau: float) -> tuple[float, float, bool]:
    mag2 = np.sum(flow.astype(np.float32) ** 2, axis=2)
    defect, area = local_defect_mask(np.sqrt(mag2), tau)
    if area >= LOCAL_DEFECT_LIMIT:
        return float(np.sqrt(mag2.mean())), area, False   # порок не локальный — маска не применяется
    keep = ~defect
    if not keep.any():
        return 0.0, area, True
    return float(np.sqrt(mag2[keep].mean())), area, True


def find_theta_star(frames: list[FrameResult], tau: float, hysteresis: int = 2) -> tuple[float | None, bool]:
    """θ* — последний «чистый» угол при повороте от 90°; чисто в диапазоне [θ*; 90°]."""
    ordered = sorted([f for f in frames if f.theta is not None], key=lambda f: -f.theta)
    if len(ordered) < hysteresis + 1:
        return None, False
    run = 0
    for i, fr in enumerate(ordered):
        run = run + 1 if fr.rms_px >= tau else 0
        if run >= hysteresis and i >= hysteresis:
            first = ordered[i - hysteresis + 1]
            prev = ordered[i - hysteresis]
            if abs(first.rms_px - prev.rms_px) < 1e-9:
                return round(prev.theta, 1), True
            t = prev.theta + (tau - prev.rms_px) * (first.theta - prev.theta) / (first.rms_px - prev.rms_px)
            return round(float(t), 1), True
    return round(ordered[-1].theta, 1), False


def verdict_for(product: str, theta_star: float | None, found: bool) -> dict:
    n = NORMS[product]
    if theta_star is None:
        return {"ok": None, "title": "НЕ ОПРЕДЕЛЕНО",
                "reason": "Недостаточно кадров с известным углом для поиска граничного угла."}
    if not found:
        return {"ok": True, "title": "ИСКАЖЕНИЯ НЕ ОБНАРУЖЕНЫ В ДИАПАЗОНЕ ЗАПИСИ",
                "reason": f"RMS не превысила τ ни на одном кадре; нижняя граница диапазона {theta_star:.1f}°. "
                          f"Расширьте диапазон поворота."}
    ok = theta_star >= n["val"] if n["op"] == ">=" else theta_star <= n["val"]
    cmp = (f"θ* = {theta_star:.1f}° при норме ≥ {n['val']:.0f}°" if n["op"] == ">="
           else f"рисунок должен быть чист при θ ≤ {n['val']:.0f}°; фактически чисто с {theta_star:.1f}°")
    return {"ok": ok, "title": "ГОДЕН" if ok else "БРАК",
            "reason": f"{n['gost']} · {n['label']} · {cmp}"}


# ============================ Нейросетевой слой ============================
class NeuralLayer:
    """Ленивая загрузка: без весов скрипт продолжает работать геометрически."""

    def __init__(self, detector_weights: str, angle_weights: str, conf: float, device: str | None):
        import torch
        from ultralytics import YOLO
        from train_angle import AngleRegressor, sin_cos_to_angle

        self.torch = torch
        self.sin_cos_to_angle = sin_cos_to_angle
        self.conf = conf
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if not Path(detector_weights).is_file():
            raise FileNotFoundError(f"нет весов детектора: {detector_weights}")
        if not Path(angle_weights).is_file():
            raise FileNotFoundError(f"нет весов регрессора: {angle_weights}")

        self.detector = YOLO(detector_weights)
        self.names = getattr(self.detector, "names", {}) or {}
        self.angle_model = AngleRegressor(pretrained=False)
        try:
            ckpt = torch.load(angle_weights, map_location=self.device, weights_only=True)
        except TypeError:                                     # torch < 2.0
            ckpt = torch.load(angle_weights, map_location=self.device)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = self.angle_model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"⚠ загрузка регрессора: missing={len(missing)}, unexpected={len(unexpected)}")
        self.angle_model.to(self.device).eval()
        print(f"Модели загружены на {self.device}: {Path(detector_weights).name}, {Path(angle_weights).name}")

    @staticmethod
    def _prep(crop_bgr: np.ndarray, size: int = 224) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))

    def process(self, frame: np.ndarray) -> tuple[list[dict], float | None]:
        torch = self.torch
        h, w = frame.shape[:2]
        results = self.detector(frame, conf=self.conf, verbose=False)
        zones, angles = [], []
        if not results or results[0].boxes is None:
            return zones, None

        crops, meta = [], []
        for box in results[0].boxes:
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 - x1 < 16 or y2 - y1 < 16:
                continue
            conf = float(box.conf[0]) if box.conf is not None else 0.0
            cls = int(box.cls[0]) if box.cls is not None else -1
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append(self._prep(crop))
            meta.append((x1, y1, x2, y2, conf, cls))

        if not crops:
            return zones, None
        batch = torch.from_numpy(np.stack(crops)).to(self.device)
        with torch.inference_mode():
            pred = self.angle_model(batch)
        deg = self.sin_cos_to_angle(pred).cpu().numpy()
        for (x1, y1, x2, y2, conf, cls), angle in zip(meta, deg):
            angle = float(angle)
            plausible = -5.0 <= angle <= 95.0
            zones.append({"bbox": [x1, y1, x2, y2], "conf": round(conf, 4),
                          "class": self.names.get(cls, str(cls)),
                          "view_angle_deg": round(angle, 2), "angle_plausible": plausible})
            if plausible:
                angles.append(min(90.0, max(0.0, angle)))
        return zones, (float(np.median(angles)) if angles else None)


# ============================ Источник угла ============================
class AngleSource:
    def __init__(self, args, total_frames: int):
        self.mode, self.mapping = "неизвестен", {}
        if args.angles_csv:
            path = Path(args.angles_csv)
            if not path.is_file():
                raise FileNotFoundError(f"нет файла углов: {path}")
            with path.open(encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=";" if ";" in path.read_text(encoding="utf-8-sig")[:200] else ",")
                for row in reader:
                    try:
                        self.mapping[int(row["frame"])] = float(row["theta"])
                    except (KeyError, TypeError, ValueError):
                        continue
            if not self.mapping:
                raise ValueError(f"{path}: ожидается колонки frame,theta")
            self.mode = "энкодер (CSV)"
        elif args.theta_start is not None and args.theta_end is not None:
            self.start, self.end = float(args.theta_start), float(args.theta_end)
            self.total = max(1, total_frames)
            self.mode = f"линейная развёртка {self.start:.0f}°→{self.end:.0f}°"

    def get(self, index: int, model_angle: float | None) -> tuple[float | None, str]:
        if index in self.mapping:
            return self.mapping[index], "энкодер"
        if hasattr(self, "start"):
            t = self.start + (self.end - self.start) * (index - 1) / max(1, self.total - 1)
            return float(t), "развёртка"
        if model_angle is not None:
            return float(model_angle), "регрессор"
        return None, "неизвестен"


# ============================ Основной проход ============================
def run(args) -> int:
    if not Path(args.video).is_file():
        raise FileNotFoundError(f"нет видео: {args.video}")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"не удалось открыть видео: {args.video} (кодек/путь)")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    layer = None
    if args.mode in ("models", "hybrid"):
        try:
            layer = NeuralLayer(args.detector, args.angle_weights, args.conf, args.device)
        except Exception as exc:
            if args.mode == "models":
                raise RuntimeError(f"нейросетевой режим недоступен: {exc}") from exc
            print(f"⚠ модели недоступны ({exc}) — работаю в геометрическом режиме")

    source = AngleSource(args, total if total > 0 else args.max_frames)
    print(f"Источник угла: {source.mode} · τ = {args.tau:.2f} px ({args.tau / PX_PER_MM:.2f} мм) · "
          f"изделие: {NORMS[args.product]['label']}")

    writer, frames, ref_gray, ref_index = None, [], None, None
    processed = 0
    try:
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if args.stride > 1 and (index - 1) % args.stride:
                continue
            if args.max_frames and processed >= args.max_frames:
                break
            processed += 1

            zones, model_angle = layer.process(frame) if layer else ([], None)
            theta, angle_src = source.get(index, model_angle)
            gray = to_reference(frame)

            if ref_gray is None or (theta is not None and (ref_index is None or theta > ref_theta)):
                if ref_gray is None or theta is None or theta > ref_theta:
                    ref_gray, ref_index, ref_theta = gray, index, theta if theta is not None else 90.0

            if args.mode == "models":
                rms_px, area, masked = 0.0, 0.0, False
            else:
                flow = dense_flow(ref_gray, gray) if ref_gray is not None else None
                rms_px, area, masked = rms_distortion(flow, args.tau) if flow is not None else (0.0, 0.0, False)

            frames.append(FrameResult(index, theta, rms_px, rms_px / PX_PER_MM, area, masked,
                                      angle_src, zones, model_angle))

            if args.save_video or not args.no_display:
                vis = frame.copy()
                for z in zones:
                    x1, y1, x2, y2 = z["bbox"]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 230, 166), 2)
                    cv2.putText(vis, f"{z['class']} {z['conf']:.2f} {z['view_angle_deg']:.0f}deg",
                                (x1, max(16, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 166), 1, cv2.LINE_AA)
                bad = rms_px >= args.tau
                label = (f"theta={theta:.1f} " if theta is not None else "theta=? ") + f"RMS={rms_px:.2f}px tau={args.tau:.2f}"
                cv2.putText(vis, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (80, 80, 255) if bad else (166, 230, 46), 2, cv2.LINE_AA)
                if args.save_video:
                    if writer is None:
                        h, w = vis.shape[:2]
                        writer = cv2.VideoWriter(str(out_dir / args.save_video),
                                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                                 max(1.0, fps / args.stride), (w, h))
                    writer.write(vis)
                if not args.no_display:
                    cv2.imshow("GlassVision — испытание по ГОСТ 33003-2014", vis)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        print("Остановлено пользователем")
                        break

            if processed % 25 == 0:
                print(f"  обработано кадров: {processed}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    if not frames:
        raise RuntimeError("не обработано ни одного кадра")

    theta_star, found = (None, False) if args.mode == "models" else find_theta_star(frames, args.tau)
    verdict = verdict_for(args.product, theta_star, found)
    if args.mode == "models":
        verdict = {"ok": None, "title": "РАКУРС ОЦЕНЁН, ИСПЫТАНИЕ НЕ ВЫПОЛНЕНО",
                   "reason": "Режим models даёт только оценку ракурса. Для θ* нужен геометрический режим."}

    model_angles = [f.model_angle for f in frames if f.model_angle is not None]
    max_rms = max(f.rms_px for f in frames)
    protocol = {
        "протокол": "Анализ видеозаписи поворота образца",
        "методика": "ГОСТ 33003-2014 (воспроизведена; аттестация методики не проводилась)",
        "дата": datetime.now().isoformat(timespec="seconds"),
        "видео": str(Path(args.video).resolve()),
        "режим": args.mode,
        "источник_угла": source.mode,
        "изделие": NORMS[args.product]["label"],
        "норматив": NORMS[args.product]["gost"],
        "критерий": (f"θ* ≥ {NORMS[args.product]['val']:.0f}°" if NORMS[args.product]["op"] == ">="
                     else f"искажения не допускаются при θ ≤ {NORMS[args.product]['val']:.0f}°"),
        "метрология": {
            "растр_px_per_mm": PX_PER_MM,
            "порог_tau_px": args.tau,
            "порог_tau_mm": round(args.tau / PX_PER_MM, 3),
            "RMS_max_px": round(max_rms, 3),
            "RMS_max_mm": round(max_rms / PX_PER_MM, 3),
            "theta_star_deg": theta_star,
            "искажения_обнаружены": found,
            "эталонный_кадр": ref_index,
        },
        "модели": ({"детектор": Path(args.detector).name, "регрессор": Path(args.angle_weights).name,
                    "порог_conf": args.conf, "зон_найдено": sum(len(f.zones) for f in frames),
                    "медианный_ракурс_deg": round(float(np.median(model_angles)), 2) if model_angles else None,
                    "роль": "вспомогательная: локализация зон и оценка ракурса"} if layer else None),
        "допущения": [
            f"τ = {args.tau:.2f} px эталонного растра — принято в проекте, подлежит калибровке по эталонным образцам",
            f"локальным считается порок площадью < {LOCAL_DEFECT_LIMIT*100:.0f} % кадра — принято в проекте; "
            "п. 6.4 ГОСТ 33003 требует лишь не учитывать локальные пороки",
            "линейная развёртка угла по кадрам предполагает равномерный поворот образца",
        ],
        "кадров_обработано": len(frames),
        "заключение": verdict["title"],
        "обоснование": verdict["reason"],
        "кадры": [{"кадр": f.index, "theta_deg": None if f.theta is None else round(f.theta, 2),
                   "источник_угла": f.angle_source, "RMS_px": round(f.rms_px, 3),
                   "RMS_mm": round(f.rms_mm, 3), "площадь_порока": round(f.defect_area, 4),
                   "маска_применена": f.masked, "ракурс_модели_deg": f.model_angle,
                   "зоны": f.zones} for f in frames],
    }

    json_path = out_dir / "protocol.json"
    json_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = out_dir / "frames.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["кадр", "theta_deg", "источник_угла", "RMS_px", "RMS_mm", "площадь_порока", "маска", "ракурс_модели"])
        for f in frames:
            w.writerow([f.index, "" if f.theta is None else f"{f.theta:.2f}", f.angle_source,
                        f"{f.rms_px:.3f}", f"{f.rms_mm:.3f}", f"{f.defect_area:.4f}",
                        int(f.masked), "" if f.model_angle is None else f"{f.model_angle:.2f}"])

    print("\n=== Результат ===")
    print(f"Кадров обработано : {len(frames)}")
    print(f"Максимальная RMS  : {max_rms:.2f} px ({max_rms / PX_PER_MM:.2f} мм)")
    print(f"θ* (угол отсутствия искажений): {theta_star if theta_star is not None else 'не определён'}")
    if model_angles:
        print(f"Медианный ракурс модели (вспомогательно): {np.median(model_angles):.1f}°")
    print(f"Заключение        : {verdict['title']}")
    print(f"Обоснование       : {verdict['reason']}")
    print(f"Протокол: {json_path}\nТаблица:  {csv_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Испытание оптических искажений по видеозаписи поворота")
    p.add_argument("--video", default="input_video.mp4")
    p.add_argument("--out", default="runs/infer")
    p.add_argument("--mode", default="hybrid", choices=["geometry", "models", "hybrid"])
    p.add_argument("--detector", default="glass_mvp/detector_v1/weights/best.pt")
    p.add_argument("--angle-weights", default="runs/angle/angle_model_best.pth")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--device", default=None)
    p.add_argument("--product", default="m0thin", choices=list(NORMS))
    p.add_argument("--tau", type=float, default=TAU_PX_DEFAULT, help="порог видимости, px эталонного растра")
    p.add_argument("--theta-start", type=float, default=None)
    p.add_argument("--theta-end", type=float, default=None)
    p.add_argument("--angles-csv", default=None, help="CSV с колонками frame,theta (энкодер)")
    p.add_argument("--stride", type=int, default=1, help="брать каждый N-й кадр")
    p.add_argument("--max-frames", type=int, default=0, help="0 — без ограничения")
    p.add_argument("--save-video", default=None, help="имя файла аннотированного видео в --out")
    p.add_argument("--no-display", action="store_true", help="без окна OpenCV (сервер/CI)")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.stride < 1:
        sys.exit("--stride должен быть ≥ 1")
    try:
        sys.exit(run(args))
    except KeyboardInterrupt:
        sys.exit("\nПрервано пользователем")
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        sys.exit(f"Ошибка: {exc}")