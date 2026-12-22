#!/usr/bin/env python3
"""ФТ-3: удержание взгляда — гистерезис и моргание.

Проверяем поведение, которого не было раньше:
1) обычное удержание на клавише даёт нажатие (базовая линия);
2) короткий уход взгляда с клавиши (промежуток между клавишами, панель текста)
   НЕ обнуляет шкалу — иначе у границы клавиши нажатие невозможно;
3) долгий уход — обнуляет (иначе нажатие «догонит» пользователя, когда он уже
   смотрит в другое место);
4) взгляд «в пустоту» дольше dwell не нажимает ничего и не падает
   (регрессия на on_key(None));
5) моргание замораживает шкалу, а не сбрасывает её.

Нажатия моделируются детерминированно: tick_dwell() вызывается напрямую с
реально измеренными координатами клавиш.

Запуск: QT_QPA_PLATFORM=offscreen python test_dwell_hysteresis.py
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication

import app as appmod
from app_config import Config

DWELL = 700


def center_of(win, key_id: str) -> tuple[float, float]:
    btn = next(k for k in win.keyboard.keys if k.key_id == key_id)
    p = win.overlay.mapFromGlobal(btn.mapToGlobal(btn.rect().center()))
    return float(p.x()), float(p.y())


def main() -> None:
    app = QApplication.instance() or QApplication([])
    win = appmod.AppWindow(Config(dwell_ms=DWELL), open_keys=True, no_camera=True)
    win.timer.stop()
    win.keyboard.layout().activate()
    for _ in range(30):
        app.processEvents()
        time.sleep(0.01)
    win._sync_overlay()

    # Точка вне клавиш — панель набранного текста сверху
    void = (win.width() / 2.0, 10.0)
    assert win.keyboard.key_at(
        win.overlay.mapToGlobal(QPoint(int(void[0]), int(void[1])))
    ) is None, "точка вне клавиш должна быть вне клавиш"

    t = [1000.0]   # мс, монотонные часы

    def step(pos, dt: float = 20.0, frozen: bool = False) -> None:
        t[0] += dt
        win.tick_dwell(pos, t[0], frozen=frozen)

    def hold(pos, ms: float, frozen: bool = False) -> None:
        end = t[0] + ms
        while t[0] < end:
            step(pos, min(20.0, end - t[0]), frozen)

    # --- 1. Обычное удержание ------------------------------------------------
    space = center_of(win, "ch: ")
    hold(space, DWELL - 150)
    assert win.text == "", "нажатие раньше времени"
    hold(space, 250)
    assert win.text == " ", f"обычное удержание не сработало: {win.text!r}"
    print("[1] удержание на ПРОБЕЛ → нажатие — OK")

    # --- 2. Короткий уход (<150 мс) не обнуляет шкалу ------------------------
    t[0] += 400                      # переждать cooldown 350 мс
    key = center_of(win, "ch:а")
    win.text = ""
    hold(key, 500)                   # набрали ~70% шкалы
    hold(void, 100)                  # короткий уход в панель текста
    assert win.text == "", "нажатие не должно случиться, пока взгляд вне клавиши"
    hold(key, 300)                   # 500 + 300 = 800 мс > 700 → нажатие
    assert win.text == "а", (
        f"короткий уход обнулил шкалу — гистерезис не работает: {win.text!r}"
    )
    print("[2] короткий уход взгляда (100 мс) шкалу не сбрасывает — OK")

    # --- 3. Долгий уход обнуляет --------------------------------------------
    t[0] += 400
    win.text = ""
    hold(key, 500)
    hold(void, 300)                  # больше _GRACE_MS → сброс
    hold(key, 300)                   # 300 < 700 → нажатия быть не должно
    assert win.text == "", f"шкала не сбросилась после долгого ухода: {win.text!r}"
    print("[3] долгий уход (300 мс) шкалу сбрасывает — OK")

    # --- 4. Взгляд «в пустоту» дольше dwell: тишина, без исключений ----------
    t[0] += 400
    win.text = ""
    hold(void, 3 * DWELL)            # раньше здесь был AttributeError on_key(None)
    assert win.text == "", f"нажатие «в пустоту»: {win.text!r}"
    print("[4] взгляд вне клавиш дольше dwell — тишина, без падения — OK")

    # --- 5. Моргание замораживает шкалу -------------------------------------
    t[0] += 400
    win.text = ""
    hold(key, 500)
    hold(key, 500, frozen=True)      # моргание: время идёт, шкала стоит
    assert win.text == "", "моргание не должно нажимать"
    hold(key, 250)                   # 500 + 250 = 750 > 700
    assert win.text == "а", f"моргание сбросило шкалу: {win.text!r}"
    print("[5] моргание замораживает (а не сбрасывает) шкалу — OK")

    win.close()
    print("\nТЕСТ ГИСТЕРЕЗИСА И МОРГАНИЯ ПРОЙДЕН ✓")


if __name__ == "__main__":
    main()