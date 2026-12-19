#!/usr/bin/env python3
"""Тесты чистой логики incubator.py: буфер, гейты, окна признаков.

Запуск: python test_incubator.py
"""

from __future__ import annotations

import math

from incubator import (FeatureBuffer, _cursor_span, _ear_ok, _head_stable,
                       _median_feats, make_feat9)


def _feats(ear=0.30, nh=0.50, nv=0.50, yaw=0.0, pitch=0.0, h=0.48, v=0.52,
           tx=0.1, ty=0.2, tz=0.5):
    return (h, v, ear, nh, nv, yaw, pitch, tx, ty, tz)


def test_feature_buffer_window() -> None:
    buf = FeatureBuffer(keep_s=4.0)
    for i in range(30):
        buf.add(1000.0 * i, _feats(h=0.001 * i))
    # держится только ~4 с: остаются t = 25..29 с (5 штук)
    assert len(buf.window(0, 29_000)) == 5
    assert len(buf.window(25_000, 29_000)) == 5
    assert len(buf.window(10_000, 15_000)) == 0, "старое вытеснено"
    buf.add(40_000.0, _feats())
    assert all(t >= 36_000.0 for (t, _) in buf.items), "окно чистится"
    print("ok: FeatureBuffer")


def test_median_and_gates() -> None:
    win = [_feats(h=0.40 + 0.01 * (i % 3), ear=0.30) for i in range(10)]
    med = _median_feats(win)
    assert med is not None and len(med) == 10
    assert 0.40 <= med[0] <= 0.42
    f9 = make_feat9(med)
    assert len(f9) == 9 and abs(f9[0] - med[0]) < 1e-9
    assert _ear_ok(win) and _head_stable(win)
    print("ok: медиана, feat9, гейты на спокойном окне")


def test_gates_reject() -> None:
    # глаза закрыты
    win = [_feats(ear=0.10) for _ in range(8)]
    assert not _ear_ok(win)
    # голова дёргается
    win = [_feats(nh=0.50 + (0.02 if i % 2 else -0.02)) for i in range(8)]
    assert not _head_stable(win)
    # слишком короткое окно
    assert _median_feats(win[:3]) is None
    print("ok: гейты бракуют закрытые глаза, голову и короткие окна")


def test_cursor_span() -> None:
    hist = [(0.0, 100, 200), (100.0, 150, 200), (200.0, 150, 260)]
    assert math.isclose(_cursor_span(hist, 0, 200), math.hypot(50, 60))
    assert _cursor_span(hist, 0, 90) == 0.0, "в окне меньше двух точек"
    print("ok: _cursor_span")


def test_label_window_semantics() -> None:
    """Клик: окно ДО клика; зонд: окно ПОСЛЕ появления."""
    buf = FeatureBuffer()
    t_click = 10_000.0
    for i in range(20):                    # кадры до клика, каждые 33 мс
        buf.add(t_click - 700 + 33 * i, _feats(h=0.30))
    win = buf.window(t_click - 600, t_click - 250)
    assert len(win) >= 5, "окно перед кликом полно"
    med = _median_feats(win)
    assert med is not None and abs(med[0] - 0.30) < 0.02
    t_probe = 20_000.0
    buf2 = FeatureBuffer()
    for i in range(30):                    # кадры после появления зонда
        buf2.add(t_probe + 100 + 33 * i, _feats(v=0.70))
    win = buf2.window(t_probe + 300, t_probe + 900)
    assert len(win) >= 5
    print("ok: окна клика/зонда наполняются правильными кадрами")


if __name__ == "__main__":
    test_feature_buffer_window()
    test_median_and_gates()
    test_gates_reject()
    test_cursor_span()
    test_label_window_semantics()
    print("ALL TESTS PASSED")
