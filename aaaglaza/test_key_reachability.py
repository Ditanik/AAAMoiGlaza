#!/usr/bin/env python3
"""Регрессионный тест: КАЖДАЯ клавиша достижима для курсора взгляда.

Это тест на тот самый дефект, из-за которого раньше нельзя было нажать «й»,
«ф», «я», «⌫», «1», «!» и «Удерж +».

Причина была в IDW: он возвращает выпуклую комбинацию координат калибровочных
якорей (веса wᵢ > 0), поэтому курсор не мог выйти за выпуклую оболочку якорей.
Сетка с отступом 10% от краёв оставляла внешние 10% экрана недостижимыми, а
клавиатура занимает почти всю ширину и высоту окна.

Тест строит синтетическую калибровку (насыщающийся взгляд — у краёв экрана
признаки растут медленнее, как у человека), затем для каждой видимой клавиши
спрашивает: если пользователь смотрит ровно в её центр, попадёт ли курсор
внутрь прямоугольника этой клавиши. Требуется 100%.

Запуск: QT_QPA_PLATFORM=offscreen python test_key_reachability.py
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

import app as appmod
from app_config import Config
from gaze.calibration import GazeCalibrator


def synthetic_user(fx: float, fy: float) -> tuple[float, float, float, float]:
    """Насыщающийся взгляд, голова неподвижна (то же, что в test_calibration.py)."""
    h = 0.5 + 0.20 * np.tanh((fx - 0.5) / 0.30)
    v = 0.5 + 0.16 * np.tanh((fy - 0.5) / 0.30)
    return float(h), float(v), 0.5, 0.5


def build_calibrator(w: int, h: int, rng) -> GazeCalibrator:
    """Калибровка на тех же 20 точках, что собирает приложение."""
    cal = GazeCalibrator(w, h)
    for col, row in appmod.CAL_ORDER:
        fx, fy = appmod._XS[col], appmod._YS[row]
        cal.start_point(fx * w, fy * h)
        f = synthetic_user(fx, fy)
        for _ in range(20):
            cal.add_sample(f[0] + rng.normal(0, 0.005), f[1] + rng.normal(0, 0.005),
                           f[2], f[3])
        assert cal.end_point()
    cal.fit()
    return cal


def key_center_overlay(win, btn) -> tuple[float, float]:
    p = win.overlay.mapFromGlobal(btn.mapToGlobal(btn.rect().center()))
    return float(p.x()), float(p.y())


def main() -> None:
    app = QApplication.instance() or QApplication([])
    rng = np.random.default_rng(11)

    win = appmod.AppWindow(Config(), open_keys=True, no_camera=True)
    win.timer.stop()
    win.keyboard.layout().activate()
    end = time.perf_counter() + 0.3
    while time.perf_counter() < end:          # даём геометрии «успокоиться»
        QApplication.processEvents()
        time.sleep(0.02)
    win._sync_overlay()

    w, h = win.width() or 1280, win.height() or 800
    cal = build_calibrator(w, h, rng)
    win.calibrator = cal
    print(f"окно {w}×{h}, клавиш: {len([k for k in win.keyboard.keys if k.isVisible()])}")

    # 1) Внешняя полоса 10% достижима. У IDW туда нельзя было попасть в
    #    принципе: прогноз — выпуклая комбинация якорей, стоящих с отступом 10%.
    for fx, name in ((0.0, "левый"), (1.0, "правый")):
        x, _ = cal.predict(*synthetic_user(fx, 0.5))
        print(f"  край экрана ({name}): x={x:.0f} из {w}")
        if fx == 0.0:
            assert 0 <= x < 0.10 * w, f"левая полоса 10% недостижима: x={x:.0f}"
        else:
            assert 0.90 * w < x < w, f"правая полоса 10% недостижима: x={x:.0f}"
    for fy, name in ((0.0, "верх"), (1.0, "низ")):
        _, y = cal.predict(*synthetic_user(0.5, fy))
        print(f"  край экрана ({name}): y={y:.0f} из {h}")
        if fy == 0.0:
            assert 0 <= y < 0.10 * h, f"верхняя полоса 10% недостижима: y={y:.0f}"
        else:
            assert 0.90 * h < y < h, f"нижняя полоса 10% недостижима: y={y:.0f}"

    # 2) КАЖДАЯ клавиша: взгляд в её центр → курсор внутри её прямоугольника
    unreachable, errors = [], []
    for btn in win.keyboard.keys:
        if not btn.isVisible():
            continue
        cx, cy = key_center_overlay(win, btn)
        tl = win.overlay.mapFromGlobal(btn.mapToGlobal(btn.rect().topLeft()))
        br = win.overlay.mapFromGlobal(btn.mapToGlobal(btn.rect().bottomRight()))
        p = cal.predict(*synthetic_user(cx / w, cy / h))
        assert p is not None
        errors.append(float(np.hypot(p[0] - cx, p[1] - cy)))
        inside = tl.x() <= p[0] <= br.x() and tl.y() <= p[1] <= br.y()
        if not inside:
            unreachable.append((btn.key_id, round(p[0]), round(p[1]),
                                round(tl.x()), round(tl.y()),
                                round(br.x()), round(br.y())))

    print(f"  средняя ошибка до центра клавиши: {np.mean(errors):.1f} px, "
          f"макс {np.max(errors):.1f} px")
    if unreachable:
        for row in unreachable:
            print("   НЕДОСТИЖИМА:", row)
    assert not unreachable, f"недостижимых клавиш: {len(unreachable)}"
    print(f"  все {len(errors)} клавиш достижимы ✓")

    win.close()
    print("\nТЕСТ ДОСТИЖИМОСТИ КЛАВИШ ПРОЙДЕН ✓")


if __name__ == "__main__":
    main()
