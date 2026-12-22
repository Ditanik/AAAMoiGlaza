#!/usr/bin/env python3
"""Сторожевой таймер камеры: признаки не должны «застывать».

Если камера перестала отдавать кадры (отключили, сменили устройство, драйвер
завис), последние признаки остаются в self.raw. Раньше приложение продолжало
их сглаживать, и курсор замирал в последней точке — выглядело как «курсор
застрял в углу». Теперь через секунду без кадров взгляд считается потерянным,
а при явной ошибке камеры курсор гасится сразу.

Проверяем:
1) признаки старше 1 с → сбрасываются, курсор исчезает;
2) свежие признаки → работают как обычно;
3) on_worker_failed() гасит курсор и сбрасывает dwell.

Запуск: QT_QPA_PLATFORM=offscreen python test_camera_watchdog.py
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

import app as appmod
from app_config import Config


class _FakeBox:
    @staticmethod
    def critical(*a, **k) -> None:
        pass


def main() -> None:
    app = QApplication.instance() or QApplication([])
    appmod.QMessageBox = _FakeBox  # чтобы on_worker_failed не открывал модальное окно

    win = appmod.AppWindow(Config(), open_keys=True, no_camera=True)
    win.timer.stop()
    for _ in range(20):
        app.processEvents()

    # 1. Признаки «зависли» — старше секунды
    win.on_features(0.5, 0.4, 0.3, 0.5, 0.5)
    win._last_feature_t = time.perf_counter() - 2.0
    win.tick()
    print(f"после 2 с без кадров: raw={win.raw}, smooth={win.smooth}, "
          f"курсор на оверлее={win.overlay._pos}")
    assert win.raw is None, "устаревшие признаки должны сбрасываться"
    assert win.smooth is None
    assert win.overlay._pos is None
    assert win.face_missing_since is not None

    # 2. Свежие признаки продолжают работать
    win.on_features(0.5, 0.4, 0.3, 0.5, 0.5)
    win.tick()
    print(f"свежие признаки: raw={None if win.raw is None else 'есть'}, "
          f"smooth={None if win.smooth is None else 'есть'}")
    assert win.raw is not None and win.smooth is not None

    # 3. Явная ошибка камеры гасит курсор сразу
    win.overlay.set_cursor((640.0, 100.0))
    win.on_worker_failed("камера отключилась")
    print(f"после ошибки камеры: raw={win.raw}, smooth={win.smooth}, "
          f"курсор на оверлее={win.overlay._pos}, dwell_key={win.dwell_key}")
    assert win.raw is None and win.smooth is None and win.overlay._pos is None
    assert win.dwell_key is None

    win.close()
    print("\nТЕСТ СТОРОЖЕВОГО ТАЙМЕРА КАМЕРЫ ПРОЙДЕН ✓")


if __name__ == "__main__":
    main()