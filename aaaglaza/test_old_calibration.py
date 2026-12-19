#!/usr/bin/env python3
"""Регрессия: старая калибровка (v1–v4) не должна молча использоваться.

Калибровки версий <5 недействительны: до v3 цели рисовались в координатах
страницы и писались как координаты окна (курсор смещён вверх на 96–128 px),
в v4 изменён вертикальный признак (от линии уголков, а не между веками),
в v5 модель заменена на ridge-полином (экстраполирует за оболочку якорей).
Поэтому приложение обязано требовать новую калибровку.

Проверяем:
1) файл версии 4 → приложение открывает калибровку, а не клавиатуру;
2) файл версии 5 → приложение открывает клавиатуру с загруженной моделью.

Запуск: QT_QPA_PLATFORM=offscreen python test_old_calibration.py
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

import app as appmod
from app_config import Config
from gaze.calibration import GazeCalibrator

W, H = 800, 600


def make_calibration(version: int) -> dict:
    """Калибровка на 9 точках + принудительная версия формата в JSON."""
    cal = GazeCalibrator(W, H)
    for fx in (0.12, 0.5, 0.88):
        for fy in (0.12, 0.5, 0.88):
            cal.start_point(fx * W, fy * H)
            for _ in range(10):
                cal.add_sample(fx, fy, 0.5, 0.5)
            assert cal.end_point()
    cal.fit()
    d = cal.to_dict()
    d["version"] = version
    return d


def main() -> None:
    app = QApplication.instance() or QApplication([])

    with tempfile.TemporaryDirectory() as td:
        old = Path(td) / "old.json"
        old.write_text(json.dumps(make_calibration(4)), encoding="utf-8")
        appmod.CAL_PATH = old

        win_old = appmod.AppWindow(Config(), no_camera=True)
        win_old.timer.stop()
        app.processEvents()
        print(f"калибровка v4: состояние = {win_old.state!r}")
        assert win_old.state == "calib", (
            "старая калибровка (v4) не должна загружаться: другая модель"
        )
        win_old.close()

        cur = Path(td) / "current.json"
        cur.write_text(json.dumps(make_calibration(5)), encoding="utf-8")
        appmod.CAL_PATH = cur

        win_new = appmod.AppWindow(Config(), no_camera=True)
        win_new.timer.stop()
        app.processEvents()
        print(f"калибровка v5: состояние = {win_new.state!r}, "
              f"модель = {win_new.calibrator is not None and win_new.calibrator.is_trained}")
        assert win_new.state == "keys", "актуальная калибровка (v5) должна загружаться"
        assert win_new.calibrator is not None and win_new.calibrator.is_trained
        win_new.close()

    print("\nТЕСТ СТАРОЙ КАЛИБРОВКИ ПРОЙДЕН ✓")


if __name__ == "__main__":
    main()