#!/usr/bin/env python3
"""«АААМоиГлаза» — скрипт трекинга взгляда (спринт 1, ФТ-1).

Захвативает видео с веб-камеры, находит лицо и радужки через
MediaPipe Face Landmarker, считает направление взгляда и моргание,
сглаживает сигнал и показывает диагностику (FPS, время кадра — НФТ-2).

Запуск:
    python gaze_tracking.py                      # веб-камера 0, зеркальный вид
    python gaze_tracking.py --camera 1           # другая камера
    python gaze_tracking.py --video file.mp4     # вместо камеры — файл
    python gaze_tracking.py --image face.jpg --save out.jpg   # один кадр
    python gaze_tracking.py --no-display --log features.csv   # без окна, в CSV

Управление (окно с видео):
    ESC / q — выход, P — пауза ввода (заготовка ФТ-10)
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from gaze import (
    DirectionClassifier,
    EMASmoother,
    EyeFeatures,
    FaceTracker,
    extract_eye_features,
    open_camera,
)

# Рисуем контуры глаз из features
from gaze.features import LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR

# --- Направления (для оверлея) ---------------------------------------------
DIR_RU = {
    "left": "ВЛЕВО",
    "right": "ВПРАВО",
    "up": "ВВЕРХ",
    "down": "ВНИЗ",
    "center": "ЦЕНТР",
}


# --- Отрисовка ---------------------------------------------------------------
def draw_overlay(
    frame: np.ndarray,
    landmarks,
    features: EyeFeatures | None,
    direction: str,
    is_blink: bool,
    fps: float,
    frame_ms: float,
    paused: bool,
) -> np.ndarray:
    """Рисует глаза, маркеры радужки и диагностику поверх кадра."""
    out = frame
    h, w = out.shape[:2]

    if landmarks is not None:
        # Контуры глаз
        for idxs in (LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR):
            pts = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in idxs], np.int32)
            cv2.polylines(out, [pts], True, (0, 220, 120), 1, cv2.LINE_AA)

    if features is not None:
        # Центры глаз и радужки
        for cx, cy in features.eye_centers_px:
            cv2.circle(out, (int(cx), int(cy)), 3, (0, 255, 255), -1, cv2.LINE_AA)
        for iris in (features.left_iris_px, features.right_iris_px):
            cv2.circle(out, (int(iris[0]), int(iris[1])), 5, (0, 140, 255), 2, cv2.LINE_AA)

        # Полоски отношений h / v
        bar_w, bar_h = 120, 10
        x0, y0 = 20, h - 70
        cv2.rectangle(out, (x0, y0), (x0 + bar_w, y0 + bar_h // 2), (60, 60, 60), -1)
        hx = int(np.clip(features.h_ratio, 0, 1) * bar_w)
        cv2.rectangle(out, (x0, y0), (x0 + hx, y0 + bar_h // 2), (0, 200, 255), -1)
        cv2.putText(out, f"h={features.h_ratio:.2f}", (x0, y0 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)

        cv2.rectangle(out, (x0, y0 + 22), (x0 + bar_w, y0 + 22 + bar_h // 2), (60, 60, 60), -1)
        vy = int(np.clip(features.v_ratio, 0, 1) * bar_w)
        cv2.rectangle(out, (x0, y0 + 22), (x0 + vy, y0 + 22 + bar_h // 2), (120, 220, 120), -1)
        cv2.putText(out, f"v={features.v_ratio:.2f}  EAR={features.ear:.2f}",
                    (x0, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)

    # Направление взгляда
    color = (80, 80, 250) if is_blink else (255, 255, 255)
    label = "МОРГАНИЕ" if is_blink else DIR_RU.get(direction, direction)
    cv2.putText(out, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2, cv2.LINE_AA)

    # Диагностика FPS / время кадра (НФТ-2)
    diag = f"FPS {fps:4.1f} | {frame_ms:5.1f} ms"
    cv2.putText(out, diag, (20, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (180, 255, 180), 1, cv2.LINE_AA)

    if paused:
        cv2.putText(out, "ПАУЗА (P)", (w // 2 - 90, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 200, 255), 2, cv2.LINE_AA)
    if landmarks is None:
        cv2.putText(out, "ЛИЦО НЕ НАЙДЕНО", (w // 2 - 140, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
    return out


# --- Лог CSV (заготовка датасета для спринта 2) ------------------------------
class FeatureLogger:
    def __init__(self, path: str | Path) -> None:
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow([
            "timestamp_ms", "face_found", "h_raw", "v_raw", "ear_raw",
            "h_smooth", "v_smooth", "direction", "blink",
        ])

    def write(self, ts_ms: int, raw, smooth_h, smooth_v, smooth_ear, direction: str, blink: bool) -> None:
        if raw is None:
            self._writer.writerow([ts_ms, 0, "", "", "", "", "", direction, int(blink)])
        else:
            self._writer.writerow([
                ts_ms, 1, f"{raw.h_ratio:.4f}", f"{raw.v_ratio:.4f}", f"{raw.ear:.4f}",
                f"{smooth_h:.4f}", f"{smooth_v:.4f}", direction, int(blink),
            ])
        self._file.flush()

    def close(self) -> None:
        self._file.close()


# --- Главный цикл -------------------------------------------------------------
def run(args: argparse.Namespace) -> int:
    mode = "image" if args.image else "video"
    tracker = FaceTracker(model_path=args.model, running_mode=mode)
    smoother = EMASmoother(alpha=args.alpha)
    clf = DirectionClassifier(h_threshold=args.threshold, v_threshold=args.threshold)
    logger = FeatureLogger(args.log) if args.log else None

    # Источник кадров
    cap = None
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"Не удалось открыть изображение: {args.image}", file=sys.stderr)
            return 1
        frames = [(img, 0)]
    elif args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"Не удалось открыть видео: {args.video}", file=sys.stderr)
            return 1
        frames = None
    else:
        # Подбор бэкенда: на Windows MSMF у части USB-камер не отдаёт кадры
        cap = open_camera(args.camera, args.width, args.height)
        if cap is None:
            print(f"Камера {args.camera} недоступна (не открылась или не отдаёт кадры). "
                  "Попробуйте --camera N или --video/--image.", file=sys.stderr)
            return 1
        frames = None

    # Окно (может быть недоступно без дисплея — тогда автоматически --no-display)
    want_display = not args.no_display
    can_display = True
    if want_display:
        try:
            cv2.namedWindow("АААМоиГлаза — трекинг взгляда", cv2.WINDOW_NORMAL)
        except cv2.error:
            can_display = False
            print("Дисплей недоступен → режим --no-display", file=sys.stderr)

    fps_ema = 0.0
    prev_ts: float | None = None  # FPS не считаем для первого кадра
    start_ts = time.perf_counter()
    paused = False
    frame_idx = 0
    frames_seen = 0
    face_hits = 0
    last_print = time.perf_counter()
    direction = "center"
    is_blink = False

    def handle(frame_bgr: np.ndarray, ts_ms: int) -> bool:
        """Обработка одного кадра. Возвращает False — выйти из цикла."""
        nonlocal fps_ema, prev_ts, paused, frame_idx, frames_seen, face_hits
        nonlocal last_print, direction, is_blink

        t0 = time.perf_counter()
        if prev_ts is None:
            fps_ema = 0.0  # первый кадр — без FPS
        else:
            dt = t0 - prev_ts
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            fps_ema = inst_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst_fps
        prev_ts = t0

        # Обработка (если не «пауза» — ФТ-10)
        landmarks = None
        if not paused:
            landmarks = tracker.process(frame_bgr, timestamp_ms=ts_ms)

        features = extract_eye_features(landmarks, frame_bgr.shape) if landmarks else None

        if features is not None:
            h_s, v_s, ear_s = smoother.update(features.h_ratio, features.v_ratio, features.ear)
            state = clf.classify(h_s, v_s, ear_s if ear_s is not None else features.ear)
            direction, is_blink = state.direction, state.is_blink
            features.h_ratio, features.v_ratio = h_s, v_s  # показываем сглаженное
        else:
            h_s = v_s = ear_s = None
            smoother.reset()  # лицо пропало — сбрасываем, чтобы не «плыло»

        frame_ms = (time.perf_counter() - t0) * 1000.0
        frames_seen += 1
        if landmarks is not None:
            face_hits += 1

        if logger is not None:
            logger.write(ts_ms, features, h_s or 0, v_s or 0, ear_s or 0, direction, is_blink)

        if args.save and args.image:
            annotated = draw_overlay(frame_bgr.copy(), landmarks, features,
                                     direction, is_blink, fps_ema, frame_ms, paused)
            cv2.imwrite(args.save, annotated)
            print(f"Сохранено: {args.save}")

        # Печать диагностики раз в секунду
        now = time.perf_counter()
        if now - last_print >= 1.0:
            last_print = now
            print(f"[{ts_ms:8d} ms] FPS={fps_ema:5.1f} frame={frame_ms:5.1f} ms "
                  f"face={'да' if landmarks else 'нет'} dir={direction} "
                  f"blink={int(is_blink)} h={features.h_ratio:.3f} v={features.v_ratio:.3f}"
                  if features else
                  f"[{ts_ms:8d} ms] FPS={fps_ema:5.1f} frame={frame_ms:5.1f} ms "
                  f"face=нет")

        # Окно
        if want_display and can_display:
            annotated = draw_overlay(frame_bgr.copy(), landmarks, features,
                                     direction, is_blink, fps_ema, frame_ms, paused)
            try:
                cv2.imshow("АААМоиГлаза — трекинг взгляда", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    return False
                if key == ord("p"):
                    paused = not paused
                    if paused:
                        smoother.reset()
            except cv2.error:
                return False

        frame_idx += 1
        return True

    try:
        if args.image:
            # Один кадр (или короткая серия для наглядности)
            img, ts = frames[0]
            if args.mirror:
                img = cv2.flip(img, 1)
            handle(img, ts)
        else:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = int((time.perf_counter() - start_ts) * 1000)
                if args.mirror:
                    frame = cv2.flip(frame, 1)
                if not handle(frame, ts_ms):
                    break
                if args.max_frames and frame_idx >= args.max_frames:
                    break
    finally:
        tracker.release()
        if cap is not None:
            cap.release()
        if logger is not None:
            logger.close()
        if want_display and can_display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    if frames_seen:
        print(f"\nИтого: кадров={frames_seen}, лицо найдено в {face_hits} "
              f"({100 * face_hits / frames_seen:.0f}%), средний FPS={fps_ema:.1f}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="«АААМоиГлаза» — трекинг взгляда с веб-камеры (спринт 1)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="индекс веб-камеры (по умолчанию 0)")
    src.add_argument("--video", type=str, help="видеофайл вместо камеры")
    src.add_argument("--image", type=str, help="изображение вместо камеры (один кадр)")
    p.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=None,
                   help="зеркалить кадр (для камеры по умолчанию да)")
    p.add_argument("--width", type=int, default=1280, help="ширина кадра камеры")
    p.add_argument("--height", type=int, default=720, help="высота кадра камеры")
    p.add_argument("--model", type=str,
                   default=str(Path(__file__).resolve().parent / "models" / "face_landmarker.task"),
                   help="путь к face_landmarker.task")
    p.add_argument("--alpha", type=float, default=0.3, help="коэффициент EMA-сглаживания (0..1]")
    p.add_argument("--threshold", type=float, default=0.10,
                   help="порог отклонения от центра для классификации направления")
    p.add_argument("--no-display", action="store_true", help="без окна с видео (сервер/тест)")
    p.add_argument("--save", type=str, help="сохранить аннотированный кадр (для --image)")
    p.add_argument("--log", type=str, help="путь к CSV-логу признаков (заготовка датасета спринта 2)")
    p.add_argument("--max-frames", type=int, default=0, help="остановиться после N кадров (0 — без лимита)")
    args = p.parse_args(argv)

    # Зеркало по умолчанию — только для живой камеры
    if args.mirror is None:
        args.mirror = args.image is None and args.video is None
    return args


if __name__ == "__main__":
    sys.exit(run(parse_args()))
