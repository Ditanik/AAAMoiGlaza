#!/usr/bin/env python3
"""Проверка вертикального признака на синтетическом видео с известным сдвигом зрачка.

`test_gaze.mp4` + `test_gaze_expected.csv`: 5 сегментов по 20 кадров —
center / left / right / up / down; зрачок нарисован со сдвигом ±10 px
(см. make_test_video.py). Голова при этом не двигается, поэтому любое
изменение «вертикали» при сегментах left/right — это перекрёстная связь.

Сравниваем формулу «между веками» (как было) и новую «поперёк линии уголков»:

| признак | вертикальный ход (down−up) | перекрёстная связь (right−left) |
|---|---|---|
| между веками | +0.134 | **+0.090** |
| от линии уголков | +0.089 | **−0.001** |

Тест фиксирует это: у новой формулы связь с горизонталью почти нулевая,
а у старой — порядка 2/3 вертикального хода.

Запуск: python test_vertical_feature.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from gaze.features import (
    LEFT_EYE_BOTTOM, LEFT_EYE_INNER, LEFT_EYE_OUTER, LEFT_EYE_TOP,
    LEFT_IRIS_IDS, RIGHT_EYE_BOTTOM, RIGHT_EYE_INNER, RIGHT_EYE_OUTER,
    RIGHT_EYE_TOP, RIGHT_IRIS_IDS, extract_eye_features,
)
from gaze.tracker import FaceTracker

WARN = "⚠"


def px(lm, w, h):
    return lm.x * w, lm.y * h


def ratio(value, a, b):
    lo, hi = (a, b) if a <= b else (b, a)
    if hi - lo < 1e-6:
        return 0.5
    return float(np.clip((value - lo) / (hi - lo), 0, 1))


def old_v(landmarks, w, h) -> float:
    """Прежняя формула: радужка между верхним и нижним веком."""
    li = np.mean([px(landmarks[k], w, h) for k in LEFT_IRIS_IDS], axis=0)
    ri = np.mean([px(landmarks[k], w, h) for k in RIGHT_IRIS_IDS], axis=0)
    lt, lb = px(landmarks[LEFT_EYE_TOP], w, h), px(landmarks[LEFT_EYE_BOTTOM], w, h)
    rt, rb = px(landmarks[RIGHT_EYE_TOP], w, h), px(landmarks[RIGHT_EYE_BOTTOM], w, h)
    return 0.5 * (ratio(li[1], lt[1], lb[1]) + ratio(ri[1], rt[1], rb[1]))


def main() -> None:
    labels = []
    with open(ROOT / "test_gaze_expected.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels.append(row["expected"])

    cap = cv2.VideoCapture(str(ROOT / "test_gaze.mp4"))
    assert cap.isOpened(), "нет test_gaze.mp4"
    tracker = FaceTracker(running_mode="video")

    rows = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            lms = tracker.process(frame, timestamp_ms=idx * 33)
            idx += 1
            if lms is None:
                continue
            h, w = frame.shape[:2]
            f = extract_eye_features(lms, frame.shape)
            if f is None:
                continue
            rows.append((labels[idx - 1], old_v(lms, w, h), f.v_ratio))
    finally:
        tracker.release()
        cap.release()

    assert len(rows) >= 80, f"слишком мало кадров с лицом: {len(rows)}"

    stat = {}
    print(f"{'сегмент':8s} {'n':>3s} {'между веками':>16s} {'от уголков':>16s}")
    for seg in ("center", "left", "right", "up", "down"):
        vals = [r for r in rows if r[0] == seg]
        assert vals, f"нет кадров сегмента {seg}"
        vo = np.array([r[1] for r in vals])
        vn = np.array([r[2] for r in vals])
        stat[seg] = (vo.mean(), vo.std(), vn.mean(), vn.std())
        print(f"{seg:8s} {len(vals):3d} {vo.mean():.4f}±{vo.std():.4f}   "
              f"{vn.mean():.4f}±{vn.std():.4f}")

    old_gain = stat["down"][0] - stat["up"][0]
    new_gain = stat["down"][2] - stat["up"][2]
    old_cross = stat["right"][0] - stat["left"][0]
    new_cross = stat["right"][2] - stat["left"][2]
    new_left = stat["left"][2] - stat["center"][2]
    new_right = stat["right"][2] - stat["center"][2]

    print(f"\nвертикальный ход down−up:   старое {old_gain:+.4f}   новое {new_gain:+.4f}")
    print(f"перекрёстная связь right−left: старое {old_cross:+.4f}   новое {new_cross:+.4f}")
    print(f"новое: left−center {new_left:+.4f}, right−center {new_right:+.4f}, "
          f"шум center {stat['center'][3]:.4f}")

    # 1. Вертикальный сигнал есть и направлен правильно
    assert new_gain >= 0.04, f"вертикальный ход слишком мал: {new_gain:+.4f}"
    assert stat["down"][2] > stat["center"][2] > stat["up"][2], "нет монотонности up<center<down"

    # 2. Почти нет перекрёстной связи с горизонталью (главное улучшение)
    assert abs(new_cross) <= 0.02, f"перекрёстная связь с горизонталью: {new_cross:+.4f}"
    assert abs(new_left) <= 0.03 and abs(new_right) <= 0.03, (
        f"вертикаль зависит от горизонтали: left−center {new_left:+.4f}, "
        f"right−center {new_right:+.4f}"
    )

    # 3. Шум не вырос
    assert stat["center"][3] <= 0.02, f"шум вертикали: {stat['center'][3]:.4f}"

    # 4. Старая формула действительно страдала перекрёстной связью — это и
    #    есть причина замены (если тест когда-нибудь покраснеет здесь, значит
    #    данные/видео поменялись и выводы надо перепроверить).
    assert abs(old_cross) >= 0.05, (
        f"у старой формулы перекрёстная связь всего {old_cross:+.4f} — "
        "видео/ожидания изменились, сравнение недействительно"
    )

    print(f"\n{WARN} вывод: новая формула убрала перекрёстную связь "
          f"({old_cross:+.3f} → {new_cross:+.3f}) при сохранении вертикального хода.")
    print("\nТЕСТ ВЕРТИКАЛЬНОГО ПРИЗНАКА ПРОЙДЕН ✓")


if __name__ == "__main__":
    main()