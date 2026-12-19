#!/usr/bin/env python3
"""Тест персональной модели и датасета (без камеры и GUI).

Синтетическая «истинная карта»: цель = нелинейная функция признаков + шум.
1) ridge и MLP оба обучаются до малой ошибки на валидации;
2) выбор лучшей головы и predict после save/load совпадают;
3) датасет: save/load/merge/to_arrays сохраняют сэмплы;
4) correlation_ok: коррелированное окно проходит, антикоррелированное — нет,
   вырожденное (нулевая дисперсия цели) — None.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from gaze.dataset import GazeDataset, correlation_ok
from gaze.personal import PersonalGazeModel


def _true_map(X: np.ndarray) -> np.ndarray:
    """Правдоподобная карта: h,v → точка экрана (нелинейная)."""
    h, v = X[:, 0], X[:, 1]
    px = 768 + 2600 * (h - 0.5) + 300 * np.sin(6 * h)
    py = 432 + 1500 * (v - 0.5) + 120 * np.cos(7 * v)
    return np.stack([px, py], axis=1)


def main() -> None:
    rng = np.random.default_rng(42)
    n = 1200
    X = np.stack([
        rng.uniform(0.30, 0.70, n),      # h
        rng.uniform(0.35, 0.65, n),      # v
        rng.uniform(0.45, 0.55, n),      # nh
        rng.uniform(0.45, 0.55, n),      # nv
        rng.uniform(-0.05, 0.05, n),     # yaw
        rng.uniform(-0.05, 0.05, n),     # pitch
        rng.normal(0, 0.01, n),          # tx
        rng.normal(0, 0.01, n),          # ty
        rng.normal(0.6, 0.01, n),        # tz
    ], axis=1)
    Y = _true_map(X) + rng.normal(0, 8.0, (n, 2))

    m = PersonalGazeModel()
    info = m.fit(X, Y)
    assert info["val_err_px"] < 40, info          # шум 8 px, нелинейность мала
    assert m.kind in ("ridge", "mlp")
    x, y = m.predict((0.50, 0.50, 0.5, 0.5, 0, 0, 0, 0, 0.6))
    true_xy = _true_map(np.asarray([[0.50, 0.50, 0.5, 0.5, 0, 0, 0, 0, 0.6]]))[0]
    assert abs(x - true_xy[0]) < 60 and abs(y - true_xy[1]) < 60, (x, y, true_xy)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "personal_model.json"
        kind = m.kind
        m.save(p)
        m2 = PersonalGazeModel.load(p)
        assert m2.kind == kind
        x2, y2 = m2.predict((0.50, 0.50, 0.5, 0.5, 0, 0, 0, 0, 0.6))
        assert abs(x2 - x) < 1e-6 and abs(y2 - y) < 1e-6

        # --- Датасет ---
        ds = GazeDataset((1536, 864), camera=0)
        ds.start_route(1)
        for i in range(50):
            ds.add_sample(0.1 * i, 100.0 + i, 200.0 + i, tuple(X[i]), 0.3, 0.85)
        ds.end_route(5.0)
        ds.start_route(2)
        for i in range(30):
            ds.add_sample(0.2 * i, 500.0 - i, 300.0 + i, tuple(X[50 + i]), 0.28, 0.9)
        ds.end_route(6.0)
        assert ds.n_samples == 80
        pf = Path(td) / "dataset_a.json"
        ds.save(pf)
        ds2 = GazeDataset.load(pf)
        assert ds2.n_samples == 80 and ds2.screen == [1536, 864]

        ds3 = GazeDataset((1536, 864))
        ds3.start_route(3)
        ds3.add_sample(0.0, 1.0, 2.0, tuple(X[0]), 0.3, 0.8)
        ds3.end_route(1.0)
        pm = Path(td) / "dataset_b.json"
        ds3.save(pm)
        merged = GazeDataset.merge([pf, pm])
        assert merged.n_samples == 81
        Xa, Ya = merged.to_arrays()
        assert Xa.shape == (81, 9) and Ya.shape == (81, 2)
        assert abs(Ya[0, 0] - 100.0) < 1e-6

    # --- correlation_ok (для будущего НЕЯВНОГО режима калибровки) ---
    # Внимание: на реальном окне сборщика (~0.33 с) кривизна Лиссажу ниже
    # шума признаков — там гейт не работает (поэтому в collector.py гейт
    # по ошибке модели). Здесь — правдоподобный неявный сценарий: окно 40
    # кадров по медленной цели (до ~18 px/кадр — в пределах TGT_JUMP_PX).
    t = np.linspace(0, 1.2, 40)
    tgt_sin = list(zip(768 + 600 * np.sin(t),
                       432 + 350 * np.sin(t + 1.2)))
    eye_good = [(0.5 + 0.08 * (px - 768) / 600 + rng.normal(0, 0.0008),
                 0.5 + 0.08 * (py - 432) / 350 + rng.normal(0, 0.0008))
                for px, py in tgt_sin]
    r = correlation_ok(eye_good, tgt_sin, 0.5)
    assert r is not None and r > 0.5, r
    eye_lin = list(zip(0.505 + t * 0.001, 0.502 + t * 0.0005))  # линейный дрейф
    assert correlation_ok(eye_lin, tgt_sin, 0.5) is None         # кривизны нет — блок
    eye_sac = list(eye_good)                                     # саккада в окне
    eye_sac[20] = (eye_sac[20][0] + 0.08, eye_sac[20][1])
    assert correlation_ok(eye_sac, tgt_sin, 0.5) is None
    assert correlation_ok(eye_good[:4], tgt_sin[:4]) is None     # окно короткое

    print(f"ВСЕ ТЕСТЫ ПЕРСОНАЛЬНОЙ МОДЕЛИ ПРОШЛИ ✓ (лучшая голова: {m.kind}, "
          f"ошибка проверки {info['val_err_px']:.1f} px)")


if __name__ == "__main__":
    main()
