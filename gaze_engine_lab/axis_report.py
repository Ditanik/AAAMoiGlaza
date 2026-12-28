"""Осевые ошибки и отклонение от центра в локальных run-*.json."""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

RELATIVE = "От центра к цели"
ANGLE_LIMIT = 45.0
ZERO_EPS = 1e-9


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _vector(value, size):
    if isinstance(value, (str, bytes)):
        return None
    try:
        if len(value) != size:
            return None
        parts = [_number(part) for part in value]
    except TypeError:
        return None
    return None if any(part is None for part in parts) else parts


def _screen(meta):
    screen = _vector(meta.get("screen"), 2) if isinstance(meta, dict) else None
    return screen if screen is not None and all(part > 0 for part in screen) else None


def planar_angle_deg(first, second):
    """Угол между плоскими векторами в градусах, 0..180."""
    cross = abs(first[0] * second[1] - first[1] * second[0])
    dot = first[0] * second[0] + first[1] * second[1]
    return math.degrees(math.atan2(cross, dot))


def _trial_key(row):
    value = row.get("trial")
    number = _number(value)
    if number is None:
        return None if value is None else str(value)
    return int(number) if number.is_integer() else number


def _trial_order(key):
    if isinstance(key, (int, float)) and not isinstance(key, bool):
        return (0, float(key), "")
    if key is None:
        return (2, 0.0, "")
    return (1, 0.0, str(key))


def _median(values):
    return float(statistics.median(values))


def analyze_report(report):
    """Свести один распакованный run-*.json без обучения и внешних путей."""
    meta = report.get("meta") if isinstance(report.get("meta"), dict) else {}
    rows = report.get("rows") if isinstance(report.get("rows"), list) else []
    screen = _screen(meta)
    raw_scenario = meta.get("scenario")
    scenario = raw_scenario.strip() if isinstance(raw_scenario, str) else ""

    valid = 0
    x_errors, y_errors = [], []
    groups = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        target = _vector(row.get("target"), 2)
        pred = _vector(row.get("pred"), 2)
        if target is None or pred is None:
            continue
        valid += 1
        key = _trial_key(row)
        group = groups.setdefault(key, {"preds": [], "targets": []})
        group["preds"].append(pred)
        group["targets"].append(target)
        if screen is not None:
            x_errors.append((pred[0] - target[0]) * screen[0])
            y_errors.append((pred[1] - target[1]) * screen[1])

    result = {
        "scenario": scenario,
        "valid_frames": valid,
        "screen": screen,
        "axis": None,
        "center": None,
    }
    if x_errors:
        result["axis"] = {
            "median_abs_x_px": _median(abs(value) for value in x_errors),
            "median_abs_y_px": _median(abs(value) for value in y_errors),
            "mean_x_px": sum(x_errors) / len(x_errors),
            "mean_y_px": sum(y_errors) / len(y_errors),
        }
    if scenario != RELATIVE:
        return result

    center = {
        "trials": [],
        "defined": 0,
        "below_45": 0,
        "median_angle_deg": None,
        "worst_angle_deg": None,
        "excluded_zero": 0,
    }
    angles = []
    for key in sorted(groups, key=_trial_order):
        group = groups[key]
        pred_px = target_px = angle = None
        zero = False
        frames = len(group["preds"])
        if screen is not None:
            pred_median = [_median(pred[i] for pred in group["preds"]) for i in range(2)]
            target_median = [_median(target[i] for target in group["targets"]) for i in range(2)]
            pred_px = [
                (pred_median[0] - 0.5) * screen[0],
                (pred_median[1] - 0.5) * screen[1],
            ]
            target_px = [
                (target_median[0] - 0.5) * screen[0],
                (target_median[1] - 0.5) * screen[1],
            ]
            if math.hypot(*pred_px) <= ZERO_EPS or math.hypot(*target_px) <= ZERO_EPS:
                zero = True
                center["excluded_zero"] += 1
            else:
                angle = planar_angle_deg(pred_px, target_px)
                angles.append(angle)
                if angle < ANGLE_LIMIT:
                    center["below_45"] += 1
        center["trials"].append(
            {
                "trial": key,
                "frames": frames,
                "pred_px": pred_px,
                "target_px": target_px,
                "angle_deg": angle,
                "zero_vector": zero,
            }
        )
    if angles:
        center["defined"] = len(angles)
        center["median_angle_deg"] = _median(angles)
        center["worst_angle_deg"] = max(angles)
    result["center"] = center
    return result


def _fmt(value, signed=False):
    if value is None:
        return "—"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _fmt_vector(vector):
    if vector is None:
        return "—"
    return f"({vector[0]:+.2f}, {vector[1]:+.2f})"


def format_analysis(result, name):
    lines = [str(name), f"  Сценарий: {result['scenario'] or '—'}"]
    lines.append(f"  Валидных кадров: {result['valid_frames']}")
    axis = result["axis"]
    if axis is None:
        reason = "нет геометрии экрана" if result["valid_frames"] else "нет валидных кадров"
        lines.append(f"  Оси X/Y: — ({reason})")
    else:
        lines.append(
            f"  |X| медиана: {_fmt(axis['median_abs_x_px'])} px; "
            f"|Y| медиана: {_fmt(axis['median_abs_y_px'])} px"
        )
        lines.append(
            "  Среднее со знаком (прогноз − цель): "
            f"X {_fmt(axis['mean_x_px'], True)} px; Y {_fmt(axis['mean_y_px'], True)} px"
        )

    center = result["center"]
    if center is not None:
        lines.append("  От центра (плоскость экрана, px; не визуальные градусы):")
        if result["screen"] is None:
            lines.append("    — нет геометрии экрана")
            lines.append("    Углы: —; <45°: 0 из 0; нулевых исключено: 0")
        elif not center["trials"]:
            lines.append("    — нет валидных кадров")
            lines.append("    Углы: —; <45°: 0 из 0; нулевых исключено: 0")
        else:
            for item in center["trials"]:
                label = "—" if item["trial"] is None else item["trial"]
                if item["pred_px"] is None:
                    detail = "— (нет геометрии экрана)"
                elif item["zero_vector"]:
                    detail = (
                        f"прогноз {_fmt_vector(item['pred_px'])} px; "
                        f"цель {_fmt_vector(item['target_px'])} px; "
                        "угол — (нулевой вектор)"
                    )
                else:
                    detail = (
                        f"прогноз {_fmt_vector(item['pred_px'])} px; "
                        f"цель {_fmt_vector(item['target_px'])} px; "
                        f"угол {_fmt(item['angle_deg'])}°"
                    )
                lines.append(f"    Цель {label} (кадров {item['frames']}): {detail}")
            if center["defined"]:
                lines.append(
                    f"    Медиана угла: {_fmt(center['median_angle_deg'])}°; "
                    f"худший: {_fmt(center['worst_angle_deg'])}°; "
                    f"<45°: {center['below_45']} из {center['defined']}; "
                    f"нулевых исключено: {center['excluded_zero']}"
                )
            else:
                lines.append(
                    "    Углы: —; <45°: 0 из 0; "
                    f"нулевых исключено: {center['excluded_zero']}"
                )
    return "\n".join(lines)


def load_report(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        report = json.load(stream)
    if not (
        isinstance(report, dict)
        and isinstance(report.get("meta"), dict)
        and isinstance(report.get("rows"), list)
        and all(isinstance(row, dict) for row in report["rows"])
    ):
        raise ValueError("bad report")
    return report


def candidate_paths(path):
    path = Path(path)
    if path.is_dir():
        return sorted(
            (
                item
                for item in path.iterdir()
                if item.is_file()
                and item.name.startswith("run-")
                and item.suffix.lower() == ".json"
            ),
            key=lambda item: item.name,
        )
    return [path]


def replay_direction(report):
    """Replay only the center-subtracted estimates. Score after motion has ended."""
    import numpy as np
    from .steering import Steering

    meta = report["meta"]
    if meta.get("scenario") != RELATIVE or meta.get("engine") != RELATIVE or not _screen(meta):
        return []
    screen = np.asarray(_screen(meta), float)
    trials = {}
    for row in report["rows"]:
        trials.setdefault(row.get("trial"), []).append(row)
    outcomes = []
    for rows in trials.values():
        controller = Steering(screen, (.5, .5))
        clock = float(rows[0]["t"])
        for row in rows:
            t = float(row["t"])
            received = t + float(row["latency_ms"]) / 1000
            if not (0 <= clock < 86400 and 0 <= t <= received < 86400 and received - clock <= 60):
                raise ValueError("Неверное время кадра")
            while clock < received:
                controller.tick(clock)
                clock += .016
            controller.update(t, row["pred"])
        movement = (controller.position - .5) * screen
        goal = (np.asarray(rows[0]["target"], float) - .5) * screen
        angle = None
        if np.linalg.norm(movement) and np.linalg.norm(goal):
            cross = movement[0]*goal[1] - movement[1]*goal[0]
            angle = float(np.degrees(np.arctan2(abs(cross), movement @ goal)))
        outcomes.append((angle, bool(np.any(abs(movement) >= screen / 2))))
    return outcomes


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m gaze_engine_lab.axis_report",
        description="Осевые ошибки X/Y и отклонение от центра по run-*.json.",
    )
    parser.add_argument("path", help="Файл run-*.json или папка с отчётами")
    parser.add_argument("--replay", action="store_true", help="Повторить движение по прогнозам с привязкой XY")
    args = parser.parse_args(argv)
    path = Path(args.path)
    if not path.exists():
        print("Файл или папка не найдены.")
        return 1
    paths = candidate_paths(path)
    if not paths:
        print("В папке нет run-*.json.")
        return 1

    blocks = []
    readable = 0
    for item in paths:
        name = item.name
        try:
            report = load_report(item)
        except (OSError, ValueError, UnicodeError):
            blocks.append(f"{name}\n  Пропущен: не удалось прочитать отчёт.")
            continue
        readable += 1
        if report["meta"].get("unit") == "attempt":
            continue  # Endpoints of cursor/zoom attempts are not frame estimates.
        if report["meta"].get("engine"):
            name += " • " + str(report["meta"]["engine"])
        blocks.append(format_analysis(analyze_report(report), name))
        if args.replay:
            try:
                outcomes = replay_direction(report)
            except (TypeError, ValueError, KeyError, IndexError, OverflowError):
                blocks.append("Для повтора нужны корректные время, задержка и координаты.")
                continue
            if outcomes:
                angles = [a for a, _ in outcomes if a is not None]
                blocks.append(
                    f"Повтор без торможения: <45° — {sum(a<45 for a in angles)}/{len(outcomes)}; "
                    f"у края — {sum(edge for _, edge in outcomes)}; "
                    f"без направления — {len(outcomes)-len(angles)}. Удержание не проверялось.")
    print("\n\n".join(blocks) or "Только попытки, нет покадровых оценок взгляда.")
    return 0 if readable else 1


if __name__ == "__main__":
    sys.exit(main())
