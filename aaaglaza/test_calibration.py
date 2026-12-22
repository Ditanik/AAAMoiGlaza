#!/usr/bin/env python3
"""Юнит-тест ФТ-2: модель калибровки взгляда на синтетических данных.

Проверяем то, что важно для реальной работы:
1) точность на свежих (не обучающих) сэмплах ≥ 85%;
2) Leave-One-Out по точкам обучения считается и не противоречит проверке;
3) КЛЮЧЕВОЕ: модель экстраполирует — предсказание для взгляда на самый край
   экрана действительно уходит к краю (IDW этого не умел: он оставался внутри
   выпуклой оболочки якорей, и внешние клавиши были недостижимы);
4) центр и клипинг за границами;
5) JSON v5: круговой обмен даёт те же предсказания без переобучения;
6) старый формат (v2, IDW) отклоняется с внятной причиной;
7) слияние проверочных сэмплов переобучает модель, но не подменяет гейт.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from gaze.calibration import FORMAT_VERSION, GazeCalibrator

W, H = 1920, 1080

# Те же 20 точек, что собирает приложение (сетка 5×4, отступ 10%)
_XS = [0.10, 0.30, 0.50, 0.70, 0.90]
_YS = [0.10, 0.10 + 0.80 / 3, 0.10 + 1.60 / 3, 0.90]


def true_feats(fx: float, fy: float) -> tuple[float, float, float, float]:
    """Синтетический «пользователь»: взгляд насыщается к краям экрана.

    Насыщение принципиально: глаз не может отклониться на произвольный угол,
    поэтому признаки у краёв растут всё медленнее. Именно поэтому нельзя
    «дотянуть» курсор до края грубой силой — нужна модель, которая умеет
    экстраполировать по этой кривой.

    Голова неподвижна (nh = nv = 0.5) — и это важно. Если задать nh/nv как
    линейную функцию координаты экрана, модель начнёт предсказывать экран по
    носу и не будет смотреть на признаки глаз: проверка станет вырожденной
    (ровно так было в прежней версии этого теста, где «валидация» давала 0 px).
    """
    h = 0.5 + 0.20 * np.tanh((fx - 0.5) / 0.30)
    v = 0.5 + 0.16 * np.tanh((fy - 0.5) / 0.30)
    return float(h), float(v), 0.5, 0.5


def noisy(rng: np.random.Generator, feat, n: int = 25, sigma: float = 0.005):
    return [
        (float(np.clip(feat[0] + rng.normal(0, sigma), 0, 1)),
         float(np.clip(feat[1] + rng.normal(0, sigma), 0, 1)),
         float(feat[2] + rng.normal(0, sigma / 3)),
         float(feat[3] + rng.normal(0, sigma / 3)))
        for _ in range(n)
    ]


def build(rng: np.random.Generator) -> GazeCalibrator:
    cal = GazeCalibrator(W, H)
    for fx in _XS:
        for fy in _YS:
            cal.start_point(fx * W, fy * H)
            for s in noisy(rng, true_feats(fx, fy)):
                cal.add_sample(*s)
            assert cal.end_point(), "точка должна засчитаться"
    return cal


def main() -> None:
    rng = np.random.default_rng(7)
    cal = build(rng)
    stats = cal.fit()
    print("fit:", stats.as_text().replace("\n", " | "))

    # 1. Свежая проверка на независимых сэмплах ≥ 85%
    fresh = []
    for fx in _XS:
        for fy in _YS:
            med = np.median(np.asarray(noisy(rng, true_feats(fx, fy))), axis=0)
            fresh.append((tuple(float(x) for x in med), fx * W, fy * H))
    vstats = cal.evaluate_validation(fresh)
    print("validation:", vstats.as_text().replace("\n", " | "))
    assert vstats.loo_hit_rate >= 0.85, f"точность {vstats.loo_hit_rate:.0%} < 85%"
    assert vstats.mean_err_px < 60, f"mean_err {vstats.mean_err_px:.1f} px"

    # 2. LOO посчитан и не хуже разумного
    assert stats.n_samples > 400
    assert stats.mean_err_px < 80, f"LOO mean {stats.mean_err_px:.1f} px"

    # 3. ЭКСТРАПОЛЯЦИЯ: взгляд на край экрана → курсор ЗАХОДИТ в крайнюю
    #    десятипроцентную полосу. У IDW туда было не попасть в принципе:
    #    он возвращал выпуклую комбинацию якорей и упирался ровно в 10%/90%.
    #    (Полностью в 0% курсор не уходит из-за насыщения взгляда — это физика,
    #    а не дефект модели; см. degree_experiment в отчёте.)
    for fx, label in ((0.00, "левый край"), (1.00, "правый край")):
        x, y = cal.predict(*true_feats(fx, 0.5))
        print(f"  {label}: предсказано x={x:.0f} из {W}")
        if fx == 0.0:
            assert 0 <= x < 0.10 * W, f"левая полоса 10% недостижима: x={x:.0f}"
        else:
            assert 0.90 * W < x < W, f"правая полоса 10% недостижима: x={x:.0f}"
    for fy, label in ((0.00, "верх"), (1.00, "низ")):
        x, y = cal.predict(*true_feats(0.5, fy))
        print(f"  {label}: предсказано y={y:.0f} из {H}")
        if fy == 0.0:
            assert 0 <= y < 0.10 * H, f"верхняя полоса 10% недостижима: y={y:.0f}"
        else:
            assert 0.90 * H < y < H, f"нижняя полоса 10% недостижима: y={y:.0f}"

    # 4. Центр и клипинг
    x, y = cal.predict(*true_feats(0.5, 0.5))
    assert abs(x - W / 2) < 120 and abs(y - H / 2) < 120, f"центр: ({x:.0f}, {y:.0f})"
    x, y = cal.predict(-0.5, 1.7, 0.5, 0.5)
    assert 0 <= x < W and 0 <= y < H, f"клип: ({x}, {y})"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cal.json"

        # 5. JSON v3: обмен без переобучения
        cal.save(p)
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["version"] == FORMAT_VERSION == 5
        assert data["model"] == "poly2ridge"
        assert data["coef"] is not None
        cal2 = GazeCalibrator.load(p)
        assert cal2 is not None and cal2.is_trained
        for probe in ((0.30, 0.70, 0.5, 0.5), (0.62, 0.22, 0.51, 0.49)):
            x1, y1 = cal.predict(*probe)
            x2, y2 = cal2.predict(*probe)
            assert abs(x1 - x2) < 1e-6 and abs(y1 - y2) < 1e-6, "JSON должен быть точным"

        # 6. Старый формат отклоняется с понятной причиной
        old = dict(data)
        old["version"] = 2
        old["coef"] = None
        p_old = Path(td) / "old.json"
        p_old.write_text(json.dumps(old), encoding="utf-8")
        loaded, reason = GazeCalibrator.load_info(p_old)
        assert loaded is None, "v2 не должен загружаться"
        assert "заново" in reason, reason

        # 7. Слияние проверочных сэмплов: переобучение, гейт не подменяется
        gate_before = cal.stats.loo_hit_rate
        n0 = len(cal.points)
        val_items = [
            (noisy(rng, true_feats(0.5, 0.5)), 0.5 * W, 0.5 * H),
            (noisy(rng, true_feats(0.31, 0.31)), 0.31 * W, 0.31 * H),
        ]
        cal.merge_val_points(val_items)
        assert len(cal.points) == n0 + 2, "слияние добавляет якоря"
        assert cal.points[-1].role == "val"
        assert cal.stats.loo_hit_rate == gate_before, "гейт не должен перезаписываться"
        assert cal.stats_final is not None, "после слияния нужна статистика модели"
        assert cal.is_trained

        # итоговое предсказание тоже должно быть внятным
        x, y = cal.predict(*true_feats(0.5, 0.5))
        assert 0 <= x < W and 0 <= y < H
        cal.save(p)
        cal5 = GazeCalibrator.load(p)
        assert cal5 is not None and cal5.points[-1].role == "val"
        assert len(cal5.points) == len(cal.points)
        assert cal5.stats_final is not None

    print("ВСЕ ТЕСТЫ КАЛИБРОВКИ ПРОШЛИ ✓")


if __name__ == "__main__":
    main()
