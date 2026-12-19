#!/usr/bin/env python3
"""Генератор синтетического тестового видео для проверки трекера.

Берёт фото лица, стирает зрачки и рисует их со смещением в заданном
направлении (center/left/right/up/down) — так можно проверить, что
классификатор направления действительно реагирует на движение глаз,
а не на движение головы (голова не двигается).

Выход: test_gaze.mp4 + test_gaze_expected.csv (метки по кадрам).
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from gaze import FaceTracker, extract_eye_features

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "test_face.jpg"
OUT = ROOT / "test_gaze.mp4"
EXPECTED = ROOT / "test_gaze_expected.csv"

SEGMENTS = [  # (направление, кол-во кадров, dx, dy) — смещение зрачка в пикселях
    ("center", 20, 0, 0),
    ("left", 20, -10, 0),
    ("right", 20, 10, 0),
    ("up", 20, 0, -10),
    ("down", 20, 0, 10),
]


def main() -> None:
    img = cv2.imread(str(SRC))
    assert img is not None, f"нет файла {SRC}"

    # Один раз измеряем положение зрачков на исходном кадре
    with FaceTracker(running_mode="image") as tracker:
        lms = tracker.process(img, 0)
    feats = extract_eye_features(lms, img.shape)
    assert feats is not None, "лицо не найдено на тестовом фото"
    irises = [feats.left_iris_px, feats.right_iris_px]
    print("Зрачки:", irises)

    h, w = img.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(OUT), fourcc, 30.0, (w, h))
    assert vw.isOpened(), "не удалось создать видео"

    rows = []
    idx = 0
    for name, n, dx, dy in SEGMENTS:
        for _ in range(n):
            frame = img.copy()
            for (cx, cy) in irises:
                # Стираем зрачок/радужку цветом склеры (пиксель между уголком и зрачком)
                sx = int(np.clip(cx + 13, 0, w - 1))
                sclera = frame[int(cy), sx].copy()
                cv2.circle(frame, (int(cx), int(cy)), 12, sclera.tolist(), -1, cv2.LINE_AA)
                # Рисуем смещённый зрачок (чуть крупнее, чтобы модель его уверенно видела)
                cv2.circle(frame, (int(cx + dx), int(cy + dy)), 6, (35, 25, 20), -1, cv2.LINE_AA)
            vw.write(frame)
            rows.append((idx, name))
            idx += 1
    vw.release()

    with open(EXPECTED, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["frame", "expected"])
        wcsv.writerows(rows)

    print(f"Сохранено {idx} кадров → {OUT}, метки → {EXPECTED}")


if __name__ == "__main__":
    main()
