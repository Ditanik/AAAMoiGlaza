"""Load recordings and evaluate models on independent, complete fixations."""

import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from gaze.smoothing import EMASmoother
from .algorithms import Model, normalize_features, valid_features

METRICS = (
    "hit_pct", "wrong_pct", "gap_pct", "mean_px", "median_px", "p95_px",
    "max_px", "jitter_px", "predict_us", "fixations",
)


def load_dataset(path):
    raw = Path(path).read_bytes()
    dataset = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(dataset, dict):
        raise ValueError("Ожидается объект JSON")
    if "fixations" not in dataset and isinstance(dataset.get("points"), list):
        dataset = {
            "version": 1,
            "id": hashlib.sha256(raw).hexdigest(),
            "kind": "real" if Path(path).name == "v2_run.json" else "unknown",
            "screen": dataset["screen"],
            "geometry": {},
            "fixations": [
                {
                    "id": str(index),
                    "role": "fit",
                    "original_role": point.get("role", "fit"),
                    "target": [point["sx"], point["sy"]],
                    "key": None,
                    "samples": [
                        {"features": row, "t": None, "tracking": True}
                        for row in point["samples"]
                    ],
                }
                for index, point in enumerate(dataset["points"])
            ],
        }
    validate_dataset(dataset)
    return dataset


def validate_dataset(dataset):
    if dataset.get("version") != 1:
        raise ValueError("Неподдерживаемая версия датасета")
    screen = np.asarray(dataset["screen"], dtype=float)
    if screen.shape != (2,) or not np.isfinite(screen).all() or np.any(screen < 1):
        raise ValueError("Неверный размер экрана")
    seen = set()
    for fixation in dataset["fixations"]:
        if fixation["id"] in seen:
            raise ValueError("Повторяется идентификатор фиксации")
        seen.add(fixation["id"])
        target = np.asarray(fixation["target"], dtype=float)
        if target.shape != (2,) or not np.isfinite(target).all():
            raise ValueError("Неверная координата цели")
        if fixation["role"] not in ("fit", "val", "test"):
            raise ValueError("Неизвестная роль фиксации")
        valid_features(fixation)
    for rect in dataset.get("geometry", {}).values():
        values = np.asarray(rect, dtype=float)
        if values.shape != (4,) or not np.isfinite(values).all() or np.any(values[2:] <= 0):
            raise ValueError("Неверная геометрия клавиш")


def key_at(geometry, position):
    px, py = position
    for key, (x, y, width, height) in geometry.items():
        if x <= px < x + width and y <= py < y + height:
            return key
    return None


def compare(dataset, names, power=1.5, epsilon=0.0004, use_head=True, alpha=1.0, drift=False, **extra):
    """Apply identical geometry and test data to each candidate."""
    validate_dataset(dataset)
    if not 0 < alpha <= 1:
        raise ValueError("Коэффициент EMA должен быть больше 0 и не больше 1")
    geometry = dataset.get("geometry", {})
    results = []
    training_roles = {"fit", "val"} if drift else {"fit"}
    fit = [item for item in dataset["fixations"] if item["role"] in training_roles]
    test = [item for item in dataset["fixations"] if item["role"] == "test"]
    for name in names:
        params = dict(power=power, epsilon=epsilon, use_head=use_head, alpha=alpha, drift=drift, **extra)
        result = {"algorithm": name, "params": params}
        results.append(result)
        try:
            model = Model(name, dataset["screen"], power, epsilon, use_head, drift).fit(fit)
            params["power"] = model.power
            result["metrics"], result["fixations"] = evaluate(model, test, geometry, alpha)
        except (ValueError, np.linalg.LinAlgError) as error:
            result["error"] = str(error)

    return {
        "version": 1,
        "dataset_id": dataset["id"],
        "kind": dataset.get("kind", "unknown"),
        "screen": dataset["screen"],
        "geometry": geometry,
        "results": results,
    }


def evaluate(model, test, geometry, alpha):
    errors, timings, jitters, details = [], [], [], []
    counts = np.zeros(3, dtype=int)
    for fixation in test:
        smoother = EMASmoother(alpha)
        trajectory = []
        for sample in fixation["samples"]:
            if not sample.get("tracking", True) or sample.get("features") is None:
                smoother.reset()
                continue
            features = normalize_features(sample["features"])
            start = perf_counter_ns()
            prediction = model.predict(features)
            timings.append((perf_counter_ns() - start) / 1000)
            trajectory.append(smoother.update(*prediction))
        if not trajectory:
            continue
        positions = np.asarray(trajectory)
        distances = np.linalg.norm(positions - fixation["target"], axis=1)
        errors.extend(distances)
        if len(positions) > 1:
            relative = positions - positions.mean(axis=0)
            jitters.append(float(np.sqrt(np.mean(np.sum(relative ** 2, axis=1)))))

        hit = None
        target_key = fixation.get("key")
        if target_key in geometry:
            keys = [key_at(geometry, position) for position in trajectory]
            target_count = keys.count(target_key)
            gaps = keys.count(None)
            counts += [target_count, len(keys) - target_count - gaps, gaps]
            hit = 100 * target_count / len(keys)
        details.append(
            {
                "id": fixation["id"],
                "target": fixation["target"],
                "key": target_key,
                "trajectory": positions.tolist(),
                "mean_px": float(distances.mean()),
                "hit_pct": hit,
            }
        )

    metrics = dict.fromkeys(METRICS)
    metrics["fixations"] = len(details)
    if errors:
        metrics.update(
            mean_px=float(np.mean(errors)),
            median_px=float(np.median(errors)),
            p95_px=float(np.percentile(errors, 95)),
            max_px=float(np.max(errors)),
            predict_us=float(np.mean(timings)),
        )
    if jitters:
        metrics["jitter_px"] = float(np.mean(jitters))
    if counts.sum():
        metrics.update(zip(("hit_pct", "wrong_pct", "gap_pct"), (100 * counts / counts.sum()).tolist()))
    return metrics, details


def control_metrics(target, typed, elapsed, corrections):
    """Measure edit-distance errors at the end of a control entry."""
    distances = list(range(len(typed) + 1))
    for index, expected in enumerate(target, 1):
        row = [index]
        for col, actual in enumerate(typed, 1):
            row.append(min(row[-1] + 1, distances[col] + 1, distances[col - 1] + (actual != expected)))
        distances = row
    errors = distances[-1]
    return {
        "duration_s": elapsed,
        "chars_per_minute": len(typed) * 60 / elapsed if elapsed > 0 else None,
        "errors": errors,
        "cer": errors / len(target) if target else None,
        "corrections": corrections,
    }
