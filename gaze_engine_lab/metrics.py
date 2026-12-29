"""Расчёт метрик измерительной части прогона."""

import math

import numpy as np


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _vector(value, size):
    try:
        if len(value) != size:
            return None
        parts = [_number(part) for part in value]
    except TypeError:
        return None
    return None if any(part is None for part in parts) else np.array(parts)


def _stats(values, unit):
    if not values:
        return {f"{name}_{unit}": None for name in ("mean", "median", "p90", "p95", "rmse")}
    values = np.asarray(values, dtype=float)
    return {
        f"mean_{unit}": float(np.mean(values)),
        f"median_{unit}": float(np.median(values)),
        f"p90_{unit}": float(np.percentile(values, 90)),
        f"p95_{unit}": float(np.percentile(values, 95)),
        f"rmse_{unit}": float(np.linalg.norm(values / math.sqrt(len(values)))),
    }


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _positive_vector(value, size):
    parts = _vector(value, size)
    return parts if parts is not None and np.all(parts > 0) else None


def _region(point):
    col, row = np.clip(np.floor(point * 3), 0, 2).astype(int)
    return f"{('top', 'middle', 'bottom')[row]}_{('left', 'center', 'right')[col]}"


def frame_error_px(row, screen):
    """Евклидово расстояние до цели или None; предсказание не обрезается."""
    screen = _positive_vector(screen, 2)
    target = _vector(row.get("target"), 2)
    pred = _vector(row.get("pred"), 2)
    if screen is None or target is None or pred is None:
        return None
    return math.hypot(*((pred - target) * screen))


def frame_jump_px(row, previous, screen):
    """Длина скачка прогноза между двумя соседними кадрами (px) или None.

    Считается движение самой точки, а не изменение ошибки: масштабирование
    на физический экран и евклидова норма как в `frame_error_px`. Возвращает
    None, если неизвестна геометрия экрана или хотя бы в одном кадре нет
    валидного прогноза. Предсказания за границами экрана не обрезаются.
    """
    screen = _positive_vector(screen, 2)
    previous_pred = _vector(previous.get("pred"), 2)
    pred = _vector(row.get("pred"), 2)
    if screen is None or pred is None or previous_pred is None:
        return None
    return math.hypot(*((pred - previous_pred) * screen))


def fixation_jumps(rows, screen):
    """Скачки точки между соседними кадрами внутри фиксации (px).

    Фиксация — соседние обработанные записи одного `trial` с одной и той же
    целью, без пропусков валидной пары координат. Две соседние записи с
    валидными прогнозами дают один скачок; потеря прогноза, смена цели или
    испытания разрывает цепочку. Цель неподвижна, поэтому скачок здесь —
    реальное движение прогноза, а не разность ошибок. Возвращает список длин
    в физических пикселях или None при неизвестной геометрии экрана.
    """
    screen = _positive_vector(screen, 2)
    if screen is None:
        return None
    jumps = []
    previous_trial = previous_target = previous_pred = None
    for row in rows:
        pred = _vector(row.get("pred"), 2)
        target = _vector(row.get("target"), 2)
        if (
            pred is not None
            and previous_pred is not None
            and target is not None
            and previous_target is not None
            and previous_trial is not None
            and row.get("trial") == previous_trial
            and np.array_equal(target, previous_target)
        ):
            jumps.append(math.hypot(*((pred - previous_pred) * screen)))
        previous_trial = row.get("trial")
        previous_target = target
        previous_pred = pred
    return jumps


def summarize(meta, rows):
    """Вернуть JSON-совместимую сводку. Доли лежат в диапазоне от 0 до 1."""
    screen = _positive_vector(meta.get("screen"), 2)
    cm = _positive_vector(meta.get("cm"), 3)
    rows = list(rows)
    jumps = fixation_jumps(rows, screen) or []
    jump_threshold = _number(meta.get("jump_threshold_px"))
    jump_over_px = jump_over_rate = None
    if jump_threshold is not None and jump_threshold > 0 and jumps:
        over = [value for value in jumps if value > jump_threshold]
        jump_over_px = len(over)
        jump_over_rate = _ratio(len(over), len(jumps))
    regions = {
        f"{y}_{x}": {"frames": 0, "valid": 0, "hits": 0, "errors": []}
        for y in ("top", "middle", "bottom")
        for x in ("left", "center", "right")
    }
    errors_px, errors_cm, errors_deg, jitter = [], [], [], []
    samples = {key: [] for key in ("latency_ms", "cpu", "ram", "fps", "gpu_mib")}
    processed = predicted = valid = hits = 0
    previous_trial = previous_residual = None

    for row in rows:
        processed += 1
        for key, values in samples.items():
            value = _number(row.get(key))
            if value is not None and value >= 0:
                values.append(value)
        target = _vector(row.get("target"), 2)
        pred = _vector(row.get("pred"), 2)
        region = regions[_region(target)] if target is not None else None
        if region is not None:
            region["frames"] += 1
        predicted += pred is not None
        if pred is None or target is None:
            previous_trial = previous_residual = None
            continue
        valid += 1
        hit = int(bool(row.get("hit")))
        hits += hit
        if region is not None:
            region["valid"] += 1
            region["hits"] += hit
        delta = pred - target
        if screen is not None:
            residual = delta * screen
            error = math.hypot(*residual)
            errors_px.append(error)
            if region is not None:
                region["errors"].append(error)
            trial = row.get("trial")
            if trial is not None and trial == previous_trial and previous_residual is not None:
                jitter.append(math.hypot(*(residual - previous_residual)))
            previous_trial, previous_residual = trial, residual
        if cm is not None:
            errors_cm.append(math.hypot(*(delta * cm[:2])))
            if meta.get("omit_angle"):
                continue
            target_ray = np.array([*((target - 0.5) * cm[:2]), cm[2]])
            pred_ray = np.array([*((pred - 0.5) * cm[:2]), cm[2]])
            errors_deg.append(
                math.degrees(
                    math.atan2(
                        np.linalg.norm(np.cross(target_ray, pred_ray)), np.dot(target_ray, pred_ray)
                    )
                )
            )

    captured = _number(meta.get("captured"))
    captured = max(processed, int(captured)) if captured is not None else processed
    duration = _number(meta.get("duration_s"))
    duration = duration if duration is not None and duration > 0 else None
    for region in regions.values():
        region.update(_stats(region.pop("errors"), "px"))
        region["hit_rate"] = _ratio(region["hits"], region["frames"])

    return {
        **_stats(errors_px, "px"),
        **_stats(errors_cm, "cm"),
        **_stats(errors_deg, "deg"),
        "jitter_px": float(np.mean(jitter)) if jitter else None,
        "jitter_pairs": len(jitter),
        **_stats(jumps, "jump_px"),
        "max_jump_px": float(np.max(jumps)) if jumps else None,
        "jump_pairs": len(jumps),
        "jump_over_px": jump_over_px,
        "jump_over_rate": jump_over_rate,
        "per_region": regions,
        "hit_rate": _ratio(hits, processed),
        "hits": hits,
        "captured": captured,
        "processed": processed,
        "predicted": predicted,
        "valid": valid,
        "skipped": captured - processed,
        "missing_prediction": processed - predicted,
        "lost": captured - predicted,
        "loss_rate": _ratio(captured - predicted, captured),
        "skip_rate": _ratio(captured - processed, captured),
        "missing_prediction_rate": _ratio(processed - predicted, processed),
        "capture_fps": _ratio(captured, duration),
        "processing_fps": _ratio(processed, duration),
        "prediction_fps": _ratio(predicted, duration),
        "camera_fps": float(np.mean(samples["fps"])) if samples["fps"] else None,
        "calibration_s": _number(meta.get("calibration_s")),
        "duration_s": _number(meta.get("duration_s")),
        **_stats(samples["latency_ms"], "latency_ms"),
        **_stats(samples["cpu"], "cpu"),
        **_stats(samples["ram"], "ram"),
        **_stats(samples["gpu_mib"], "gpu_mib"),
    }
