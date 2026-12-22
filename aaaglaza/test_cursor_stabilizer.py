#!/usr/bin/env python3
"""Стабилизатор курсора: медиана по окну времени.

Проверяем:
1) одиночный выброс (шум кадра) не двигает курсор;
2) устойчивое перемещение взгляда курсор отрабатывает (без «залипания»);
3) reset() очищает окно.

Запуск: python test_cursor_stabilizer.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gaze.smoothing import CursorStabilizer

DT = 1 / 30


def main() -> None:
    st = CursorStabilizer(window_s=0.45)

    # 1. Одиночный выброс не должен двигать курсор
    for _ in range(20):
        st.update(100.0, 100.0, DT)
    peak = 0.0
    peak = max(peak, abs(st.update(300.0, 100.0, DT)[0] - 100.0))
    for _ in range(6):
        peak = max(peak, abs(st.update(100.0, 100.0, DT)[0] - 100.0))
    print(f"реакция на одиночный выброс: {peak:.1f} px")
    assert peak < 2.0, f"выброс прошёл в курсор: {peak:.1f} px"

    # 2. Устойчивый перевод взгляда отрабатывается
    for _ in range(30):
        x, y = st.update(400.0, 100.0, DT)
    print(f"после перевода на 400: x={x:.1f} (ожидалось 400)")
    assert abs(x - 400.0) < 2.0, x

    # 3. reset очищает окно
    st.reset()
    x, y = st.update(50.0, 50.0, DT)
    print(f"после reset: x={x:.1f}, y={y:.1f}")
    assert (x, y) == (50.0, 50.0)

    print("\nТЕСТ СТАБИЛИЗАТОРА КУРСОРА ПРОЙДЕН ✓")


if __name__ == "__main__":
    main()