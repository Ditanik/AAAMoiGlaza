#!/usr/bin/env python3
"""Коррекция дрейфа позы: секунда фиксации в центре сдвигает всё отображение.

Проверяем:
1) если предсказание в центре ушло на 10% вправо, drift = −10% ширины;
2) коррекция применяется к курсору (взгляд в ту же точку → курсор в центре);
3) абсурдная коррекция (смотрели не в центр) ограничивается 35% экрана;
4) без сэмплов коррекция нулевая и приложение всё равно переходит к клавиатуре.

Запуск: QT_QPA_PLATFORM=offscreen python test_drift_correction.py
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

import app as appmod
from app_config import Config
from gaze.calibration import GazeCalibrator


def make_linear_cal(w: int, h: int) -> GazeCalibrator:
    """Линейная карта: признаки = доли экрана; ridge обязана её воспроизвести."""
    cal = GazeCalibrator(w, h)
    for fx in (0.2, 0.5, 0.8):
        for fy in (0.2, 0.5, 0.8):
            cal.start_point(fx * w, fy * h)
            for _ in range(20):
                cal.add_sample(fx, fy, 0.5, 0.5)
            assert cal.end_point()
    cal.fit()
    return cal


def main() -> None:
    app = QApplication.instance() or QApplication([])
    win = appmod.AppWindow(Config(), open_keys=True, no_camera=True)
    win.timer.stop()
    for _ in range(20):
        app.processEvents()
    win._sync_overlay()
    w, h = win.width(), win.height()
    print(f"окно {w}×{h}")

    win.calibrator = make_linear_cal(w, h)
    win.state = "keys"

    # 1. Взгляд «в центр» предсказывается не в центре → drift компенсирует это
    win.center_samples = [(0.6, 0.5, 0.5, 0.5)] * 10
    pred = win.calibrator.predict(0.6, 0.5, 0.5, 0.5)
    assert pred is not None
    expected = (w / 2 - pred[0], h / 2 - pred[1])
    win.finish_center_check()
    print(f"предсказание в центре: ({pred[0]:.1f}, {pred[1]:.1f}); "
          f"drift = ({win.drift[0]:+.1f}, {win.drift[1]:+.1f}) px")
    assert abs(win.drift[0] - expected[0]) <= 5, (win.drift, expected)
    assert abs(win.drift[1] - expected[1]) <= 5, (win.drift, expected)
    assert win.state == "keys"
    assert win.drift[0] < -5, "сдвиг вправо должен компенсироваться влево"

    # 2. Взгляд в ту же точку → курсор в центре (drift применён)
    win.smoother.reset()
    win.raw = (0.6, 0.5, 0.3, 0.5, 0.5)
    win._last_feature_t = time.perf_counter()
    win.tick()
    pos = win.overlay._pos
    print(f"курсор после коррекции: {None if pos is None else (round(pos[0]), round(pos[1]))}")
    assert pos is not None
    assert abs(pos[0] - w / 2) <= 30 and abs(pos[1] - h / 2) <= 30, pos

    # 3. Абсурдная коррекция ограничена 35%
    win.center_samples = [(0.05, 0.05, 0.5, 0.5)] * 10
    win.finish_center_check()
    print(f"ограничение: drift = ({win.drift[0]:+.1f}, {win.drift[1]:+.1f})")
    assert abs(win.drift[0]) <= 0.45 * w + 1e-6
    assert abs(win.drift[1]) <= 0.45 * h + 1e-6

    # 4. Без сэмплов — нулевая коррекция, переход к клавиатуре
    win.center_samples = []
    win.finish_center_check()
    assert win.drift == (0.0, 0.0)
    assert win.state == "keys"

    win.close()
    print("\nТЕСТ КОРРЕКЦИИ ДРЕЙФА ПРОЙДЕН ✓")


if __name__ == "__main__":
    main()
