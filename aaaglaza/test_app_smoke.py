#!/usr/bin/env python3
"""Дымовой тест приложения без камеры и дисплея (QT_QPA_PLATFORM=offscreen).

Проверяет:
1) построение окна калибровки и клавиатуры без исключений;
2) dwell-логику: фиксация взгляда на клавише «ПРОБЕЛ» ≥ dwell_ms → нажатие;
3) быстрый «пролёт» взгляда по клавишам не вызывает нажатий (ФТ-3);
4) «Пауза» блокирует ввод (ФТ-10).
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

import app as appmod
from testing_profile import temporary_profile
from app_config import Config
from gaze.calibration import GazeCalibrator


def wait_ms(ms: int) -> None:
    end = time.perf_counter() + ms / 1000.0
    while time.perf_counter() < end:
        QApplication.processEvents()
        time.sleep(0.01)


def key_center_overlay(win, key_id: str) -> tuple[float, float]:
    btn = next(k for k in win.keyboard.keys if k.key_id == key_id)
    g = btn.mapToGlobal(btn.rect().center())
    p = win.overlay.mapFromGlobal(g)
    return float(p.x()), float(p.y())


def inject_at(win, key_id: str) -> None:
    """Ставит «взгляд» в центр клавиши key_id (калибр и координаты
    пересчитываются каждый кадр — окно offscreen может менять размер)."""
    sx, sy = key_center_overlay(win, key_id)
    w = win.width() or 800
    h = win.height() or 600
    win.calibrator = make_calibrator(w, h)
    win.on_features(sx / w, sy / h, 0.35, 0.5, 0.5)
    win.tick()


def make_calibrator(w: int, h: int) -> GazeCalibrator:
    """Идентичная карта: сетка3×3 → (fx·w, fy·h), без шума."""
    cal = GazeCalibrator(w, h)
    for fx in (0.12, 0.5, 0.88):
        for fy in (0.12, 0.5, 0.88):
            cal.start_point(fx * w, fy * h)
            for _ in range(10):
                cal.add_sample(fx, fy, 0.5, 0.5)
            cal.end_point()
    cal.fit()
    return cal


@temporary_profile()
def main() -> None:
    app = QApplication.instance() or QApplication([])

    # --- 1. Окно калибровки строится и тикает без камеры ---
    win_cal = appmod.AppWindow(Config(), force_calib=True, no_camera=True)
    win_cal.timer.stop()
    for _ in range(30):
        win_cal.tick()
    assert win_cal.state == "calib", win_cal.state
    win_cal.close()
    wait_ms(100)
    print("[1] окно калибровки строится и тикает — OK")

    # --- 2. Окно клавиатуры + dwell ---
    win = appmod.AppWindow(Config(dwell_ms=700), open_keys=True, no_camera=True)
    win.calibrator = make_calibrator(800, 600)
    win.timer.stop()
    win.keyboard.layout().activate()
    wait_ms(300)          # даём геометрии «успокоиться»
    win._sync_overlay()

    # 2а: удержание на «ПРОБЕЛ» → нажатие
    t_end = time.perf_counter() + 1.3
    while time.perf_counter() < t_end:
        inject_at(win, "ch: ")
        QApplication.processEvents()
        time.sleep(0.02)
    assert " " in win.text, f"dwell не сработал, text={win.text!r}"
    print("[2а] удержание 0.7 с на ПРОБЕЛ → нажатие — OK")

    # 2б: быстрый пролёт по клавишам (< dwell на каждую) → тишина
    win.text = ""
    keys = [k.key_id for k in win.keyboard.keys if k.key_id.startswith("ch:")][:10]
    t_end = time.perf_counter() + 1.0
    i = 0
    while time.perf_counter() < t_end:
        inject_at(win, keys[i % len(keys)])
        QApplication.processEvents()
        time.sleep(0.03)   # 30 мс на клавишу
        i += 1
    assert win.text == "", f"ложные нажатия при пролёте: {win.text!r}"
    print("[2б] пролёт взгляда по 10 клавишам за 1 с без нажатий — OK")

    # 2в: пауза блокирует ввод (ФТ-10)
    win.paused = True
    win.overlay.set_paused(True)
    t_end = time.perf_counter() + 0.9
    while time.perf_counter() < t_end:
        inject_at(win, "ch: ")
        QApplication.processEvents()
        time.sleep(0.02)
    assert win.text == "", f"в паузе не должно быть нажатий: {win.text!r}"
    print("[2в] «Пауза» блокирует ввод — OK")

    win.close()
    print("\nВСЕ ТЕСТЫ ПРИЛОЖЕНИЯ ПРОШЛИ ✓")


if __name__ == "__main__":
    main()
