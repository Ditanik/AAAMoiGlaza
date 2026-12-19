#!/usr/bin/env python3
"""Коррекция дрейфа: сдвиг ВХОДНЫХ признаков, а не выхода.

Сдвиг выхода на −300 px обрезал нижнюю часть экрана (нижние клавиши
становились недостижимыми). Сдвиг входа сохраняет диапазон модели.

Проверяем:
1) взгляд в центр, предсказанный на 10% правее, даёт сдвиг признаков −0.1;
2) после коррекции тот же взгляд даёт курсор в центре;
3) нижняя часть экрана остаётся достижимой (курсор не «обрезан»);
4) абсурдный сдвиг ограничен 0.15;
5) без сэмплов коррекция нулевая и приложение переходит к клавиатуре.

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

    # 1. Взгляд «в центр», предсказанный правее центра → сдвиг признаков влево.
    #    Ожидаемое значение считаем по локальной производной самой модели:
    #    ridge сжимает наклон, и номинальные W px/ед. не подходят.
    win.center_samples = [(0.6, 0.5, 0.5, 0.5)] * 10
    p = win.calibrator.predict(0.6, 0.5, 0.5, 0.5)
    ph1 = win.calibrator.predict(0.6 + 1e-4, 0.5, 0.5, 0.5)
    ph0 = win.calibrator.predict(0.6 - 1e-4, 0.5, 0.5, 0.5)
    slope = (ph1[0] - ph0[0]) / 2e-4
    expected = (w / 2 - p[0]) / slope
    win.finish_center_check()
    print(f"сдвиг признаков: ({win.feat_offset[0]:+.3f}, {win.feat_offset[1]:+.3f}); "
          f"ожидалось ({expected:+.3f}, 0)")
    assert abs(win.feat_offset[0] - expected) <= 1e-3, (win.feat_offset, expected)
    assert abs(win.feat_offset[1]) <= 1e-3, win.feat_offset
    assert win.feat_offset[0] < -0.01, "сдвиг вправо должен компенсироваться влево"
    assert win.state == "keys"

    # 2. Тот же взгляд → курсор в центре
    win.smoother.reset()
    win.stabilizer.reset()
    win.raw = (0.6, 0.5, 0.3, 0.5, 0.5)
    win._last_feature_t = time.perf_counter()
    win.tick()
    pos = win.overlay._pos
    print(f"курсор после коррекции: {None if pos is None else (round(pos[0]), round(pos[1]))}")
    assert pos is not None
    assert abs(pos[0] - w / 2) <= 30 and abs(pos[1] - h / 2) <= 30, pos

    # 3. Нижняя часть экрана достижима: взгляд вниз даёт курсор внизу,
    #    а не «обрезается» сдвигом (сдвиг выхода дал бы максимум ~0.5H)
    win.smoother.reset()
    win.stabilizer.reset()
    win.raw = (0.5, 0.9, 0.3, 0.5, 0.5)
    win._last_feature_t = time.perf_counter()
    win.tick()
    pos = win.overlay._pos
    print(f"курсор при взгляде вниз: {None if pos is None else (round(pos[0]), round(pos[1]))}")
    assert pos is not None and pos[1] > 0.7 * h, pos

    # 4. Абсурдный сдвиг ограничен 0.15
    win.center_samples = [(0.95, 0.95, 0.5, 0.5)] * 10
    win.finish_center_check()
    print(f"ограничение: ({win.feat_offset[0]:+.3f}, {win.feat_offset[1]:+.3f})")
    assert abs(win.feat_offset[0]) <= 0.15 + 1e-9
    assert abs(win.feat_offset[1]) <= 0.15 + 1e-9

    # 5. Без сэмплов — нулевая коррекция
    win.center_samples = []
    win.finish_center_check()
    assert win.feat_offset == (0.0, 0.0)
    assert win.state == "keys"

    # 6. Кнопка «Центр» перемеряет дрейф, не проходя калибровку заново
    win.on_key("center")
    print(f"после «Центр»: state={win.state!r}, phase={win.cal_phase!r}")
    assert win.state == "calib" and win.cal_phase == "center"

    win.close()
    print("\nТЕСТ КОРРЕКЦИИ ДРЕЙФА ПРОЙДЕН ✓")


if __name__ == "__main__":
    main()