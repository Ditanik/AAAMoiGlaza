"""Offline comparisons on held-out, aggregated fixation data. No app profile import."""
import argparse
import json
from pathlib import Path

import numpy as np

from .models import ALGORITHMS, FEATURE_SCHEMA, Point, evaluate, fit


def angular_errors(targets, predictions, geometry_mm):
    """Angle between rays for a fixed observer centered in front of a flat screen."""
    geometry = np.asarray(geometry_mm, dtype=float)
    if geometry.shape != (3,) or not np.isfinite(geometry).all() or np.any(geometry <= 0):
        raise ValueError("Нужны ширина, высота и дистанция в миллиметрах")

    def rays(xy):
        xy = np.asarray(xy, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all() or not len(xy):
            raise ValueError("Неверный формат координат")
        vectors = np.column_stack(((xy - .5) * geometry[:2], np.full(len(xy), geometry[-1])))
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    a, b = rays(targets), rays(predictions)
    if a.shape != b.shape:
        raise ValueError("Число целей и предсказаний не совпадает")
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a*b).sum(axis=1)))


def compare_profile(data, geometry_mm=None, prefix=None):
    if data["version"] not in (1, 2) or data["schema"] != FEATURE_SCHEMA:
        raise ValueError("Неизвестный формат признаков")
    entry = data["current"]
    if entry.get("keyboard_bounds"):
        raise ValueError("Нужен профиль всего экрана")
    training = [Point(**p) for p in entry["training"]]
    checks = [Point(**p) for p in entry["verification"]]
    if prefix is not None:
        if not 6 <= prefix <= len(training):
            raise ValueError("Не хватает обучающих точек для заданного среза")
        training = training[:prefix]
    # Check and train are different phases of the same acquisition session.
    # Require disjoint target positions and fixation identities.
    targets = {p.xy for p in training}
    ids = {(p.session, p.identifier) for p in training if p.identifier}
    if any(p.xy in targets or (p.session, p.identifier) in ids for p in checks):
        raise ValueError("Контрольные метки пересекаются с обучением")
    if any(p.frames.shape[1] != 10 for p in training + checks):
        raise ValueError("Несовместимые признаки")
    result = {}
    for algorithm in ALGORITHMS:
        report = evaluate(fit(training, algorithm), checks, entry["screen_size"])
        # Saved medians cannot be used to measure tracking stability or latency.
        summary = {k: report[k] for k in ("mean_px", "median_px", "p90_px", "p95_px", "rmse_px",
                                        "diagonal_fraction", "hit_rate", "count", "unclipped_mean_px")}
        if geometry_mm is not None:
            summary["mean_angle_deg"] = float(angular_errors(report["targets_xy"], report["predicted_xy"],
                                                            geometry_mm).mean())
        result[algorithm] = summary
    return {"source": "profile_medians", "screen_size": entry["screen_size"], "training": len(training),
            "checks": len(checks), "geometry_mm": geometry_mm, "algorithms": result}


def main():
    parser = argparse.ArgumentParser(description="Сравнить методы на сохранённых фиксациях одного профиля")
    parser.add_argument("profile", type=Path)
    parser.add_argument("--prefix", type=int, help="Сколько первых обучающих фиксаций использовать")
    parser.add_argument("--geometry-mm", nargs=3, type=float, metavar=("WIDTH", "HEIGHT", "DISTANCE"))
    args = parser.parse_args()
    try:
        data = json.loads(args.profile.read_text(encoding="utf-8-sig"))
        print(json.dumps(compare_profile(data, args.geometry_mm, args.prefix), indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
