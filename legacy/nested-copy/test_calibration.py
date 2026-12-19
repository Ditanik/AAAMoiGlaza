#!/usr/bin/env python3
"""Юнит-тест ФТ-2: IDW-модель калибровки на синтетических данных.

Симулируем9 точек калибровки с шумом веб-камеры и «шумом головы»,
проверяем:
1) обучение и предсказание на свежих (не обучающих) сэмплах —
   попадания в зону допуска ≥85% (норма ТЗ);
2) центр экрана предсказывается близко к центру;
3) клипинг за границами экрана;
4) JSON-круговой обмен и совместимость со старым форматом (только h,v).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from gaze.calibration import GazeCalibrator

W, H = 1920, 1080
M = 0.12
GRID = [M, 0.5, 1.0 - M]


def make_samples(rng: np.random.Generator, h0: float, v0: float,
                 nh0: float, nv0: float, n: int = 25) -> list[tuple[float, ...]]:
    return [
        (float(np.clip(h0 + rng.normal(0, 0.006), 0, 1)),
         float(np.clip(v0 + rng.normal(0, 0.006), 0, 1)),
         float(nh0 + rng.normal(0, 0.002)),
         float(nv0 + rng.normal(0, 0.002)))
        for _ in range(n)
    ]


def main() -> None:
    rng = np.random.default_rng(42)
    cal = GazeCalibrator(W, H)

    # Истинная «карта мира»: признаки из положения точки на экране
    def true_feats(fx: float, fy: float) -> tuple[float, float, float, float]:
        h = 0.5 + (fx - 0.5) * 1.6
        v = 0.5 + (fy - 0.5) * 1.6
        nh = 0.5 + (fx - 0.5) * 0.12   # голова слегка поворачивается вслед
        nv = 0.5 + (fy - 0.5) * 0.12
        return h, v, nh, nv

    # Обучающие сэмплы (9 точек)
    for fx in GRID:
        for fy in GRID:
            cal.start_point(fx * W, fy * H)
            for s in make_samples(rng, *true_feats(fx, fy)):
                cal.add_sample(*s)
            assert cal.end_point(), "точка должна засчитаться"

    stats = cal.fit()
    print("fit:", stats.as_text().replace("\n", " | "))

    # 1. Свежая проверка: новые сэмплы той же карты → точность ≥85%
    fresh = []
    for fx in GRID:
        for fy in GRID:
            med = np.median(np.asarray(make_samples(rng, *true_feats(fx, fy))), axis=0)
            fresh.append((tuple(float(x) for x in med), fx * W, fy * H))
    vstats = cal.evaluate_validation(fresh)
    print("validation:", vstats.as_text().replace("\n", " | "))
    assert vstats.loo_hit_rate >= 0.85, f"точность {vstats.loo_hit_rate:.2f} < 0.85"
    assert vstats.mean_err_px < 60, f"mean_err {vstats.mean_err_px:.1f} px"

    # 2. Центр экрана
    x, y = cal.predict(0.5, 0.5, 0.5, 0.5)
    assert abs(x - W / 2) < 150 and abs(y - H / 2) < 150, f"центр: ({x:.0f}, {y:.0f})"

    # 3. Клипинг
    x, y = cal.predict(-0.5, 1.7, 0.5, 0.5)
    assert 0 <= x < W and 0 <= y < H, f"клип: ({x}, {y})"

    # 4. JSON-круговой обмен + старый формат (только h, v)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cal.json"
        cal.save(p)
        cal2 = GazeCalibrator.load(p)
        assert cal2 is not None and cal2.is_trained
        assert cal2.idw_power == 1.5
        assert cal.to_dict()["idw_power"] == 1.5
        x1, y1 = cal.predict(0.3, 0.7, 0.5, 0.5)
        x2, y2 = cal2.predict(0.3, 0.7, 0.5, 0.5)
        assert abs(x1 - x2) < 1e-6 and abs(y1 - y2) < 1e-6

        # Старый формат: samples = [[h, v], ...] → должен загрузиться
        import json
        old = json.loads(p.read_text(encoding="utf-8"))
        old.pop("idw_power", None)
        for pt in old["points"]:
            pt["samples"] = [s[:2] for s in pt["samples"]]
        p_old = Path(td) / "old.json"
        p_old.write_text(json.dumps(old), encoding="utf-8")
        cal3 = GazeCalibrator.load(p_old)
        assert cal3 is not None and cal3.is_trained, "старый формат должен загружаться"
        assert cal3.idw_power == 2.0, "старые файлы сохраняют прежнюю степень"
        bad = cal.to_dict()
        for invalid in (0, -1, float("nan"), float("inf")):
            bad["idw_power"] = invalid
            try:
                GazeCalibrator.from_dict(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("некорректная степень должна отклоняться")

        # 5. Слияние проверочных сэмплов: роль «val», предсказание работает,
        #    роль переживает JSON-круговой обход
        n0 = len(cal.points)
        val_items = [
            (make_samples(rng, 0.5, 0.5, 0.5, 0.5), 0.5 * W, 0.5 * H),
            (make_samples(rng, 0.31, 0.31, 0.5, 0.5), 0.31 * W, 0.31 * H),
        ]
        cal.merge_val_points(val_items)
        assert len(cal.points) == n0 + len(val_items), "слияние добавляет якоря"
        assert cal.points[-1].role == "val", "новые якоря — роль val"
        assert cal.is_trained
        x1, y1 = cal.predict(0.5, 0.5, 0.5, 0.5)
        assert 0 <= x1 < W and 0 <= y1 < H, "предсказание после слияния работает"
        cal.save(p)
        cal5 = GazeCalibrator.load(p)
        assert cal5 is not None and cal5.points[-1].role == "val", \
            "роль val переживает сохранение"
        assert len(cal5.points) == len(cal.points)

    print("ВСЕ ТЕСТЫ КАЛИБРОВКИ ПРОШЛИ ✓")


if __name__ == "__main__":
    main()
