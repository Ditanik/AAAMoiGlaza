import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from collections import Counter, defaultdict, deque

import numpy as np

from .models import ALGORITHMS, Point, evaluate, fit


PHRASES = (
    "Сегодня утром выглянуло солнце",
    "За окном медленно падает снег",
    "В среду мы встретимся у метро",
)


class MeasurementHistory:
    """Keep local aggregate measurements across sessions, without drafts or camera samples."""

    fields = {
        "typing": {"session", "profile_revision", "cohort", "phrase", "method", "dwell_ms", "model_label", "algorithm",
                   "seconds", "wpm_5_chars", "cer", "corrections", "input_sources", "letter_attempts",
                   "letter_action_hit_rate", "camera_fps", "fps_range", "created"},
        "accuracy": {"session", "measurement_session", "profile_revision", "method", "algorithm", "coverage", "normal", "head_shift",
                   "moving", "created", "camera_fps", "expected_per_pose"},
    }

    def __init__(self, path):
        self.path = Path(path)
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            self.records = {
                kind: [self._filtered(kind, record) for record in saved.get(kind, [])[-40:] if isinstance(record, dict)]
                for kind in self.fields
            }
        except (OSError, ValueError, TypeError, AttributeError):
            self.records = {kind: [] for kind in self.fields}

    def _filtered(self, kind, report):
        data = {field: report[field] for field in self.fields[kind] if field in report}
        if kind == "typing" and data.get("phrase", "").casefold() not in {phrase.casefold() for phrase in PHRASES}:
            data.pop("phrase", None)
        return data

    def add(self, kind, report):
        entries = [*self.records[kind], self._filtered(kind, report)][-40:]
        self.records[kind] = entries
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as file:
                temporary = Path(file.name)
                json.dump(self.records, file, ensure_ascii=False, allow_nan=False)
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def edit_distance(reference, entered):
    row = list(range(len(entered) + 1))
    for index, expected in enumerate(reference, 1):
        next_row = [index]
        for column, actual in enumerate(entered, 1):
            next_row.append(min(row[column] + 1, next_row[-1] + 1,
                                row[column - 1] + (actual != expected)))
        row = next_row
    return row[-1]


def typing_metrics(reference, entered, elapsed, corrections):
    return {
        "seconds": round(elapsed, 2),
        "wpm_5_chars": round(len(entered) / 5 * 60 / max(elapsed, 1), 2),
        "cer": round(edit_distance(reference, entered) / max(len(reference), 1), 4),
        "corrections": corrections,
    }


def algorithms(training, checks, screen_size, *, hit_box=(.045, .055), expected_per_pose=None):
    """Fit once per method on the same training fixations and score held-out blocks."""
    training, checks = tuple(training), tuple(checks)
    if not training:
        raise ValueError("Нет обучающих фиксаций")
    partitions = defaultdict(list)
    for point in checks:
        partitions[point.pose or "normal"].append(point)
    expected = dict(expected_per_pose) if isinstance(expected_per_pose, dict) else {
        pose: expected_per_pose for pose in partitions if expected_per_pose is not None
    }
    results = {}
    trained_ids = {point.identifier for point in training if point.identifier}
    if trained_ids.intersection(point.identifier for point in checks):
        raise ValueError("Фиксации обучения и проверки пересекаются")
    training_sessions = {point.session for point in training if point.session}
    if training_sessions.intersection(point.session for point in checks):
        raise ValueError("Сессии обучения и проверки пересекаются")
    poses = list(dict.fromkeys([*partitions, *expected]))
    for algorithm in ALGORITHMS:
        started = time.perf_counter()
        try:
            model = fit(training, algorithm)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
            results[algorithm] = {"error": str(error)}
            continue
        fit_ms = (time.perf_counter() - started) * 1000
        # Match the live per-frame prediction path. Feature extraction and UI delivery
        # are measured separately, since they are shared by all these mappers.
        prediction_ms = []
        lost = low_confidence = 0
        for point in checks:
            for frame in point.frames:
                started = time.perf_counter_ns()
                predicted = model.predict(frame)
                prediction_ms.append((time.perf_counter_ns() - started) / 1e6)
                lost += predicted is None
                low_confidence += int(predicted is not None and predicted.confidence < .48)
        results[algorithm] = {
            "fit_ms": round(fit_ms, 3),
            "all": evaluate(model, checks, screen_size, hit_box=hit_box) if checks else {},
            "pose": {pose: evaluate(model, partitions[pose], screen_size, hit_box=hit_box)
                     for pose in poses if partitions[pose]},
            "coverage": {pose: {"observed": len(partitions[pose]), "expected": expected.get(pose)}
                         for pose in poses},
            "training_fixations": len(training),
            "prediction_frames": len(prediction_ms),
            "prediction_failed_frames": lost,
            "low_confidence_frames": low_confidence,
        }
        if prediction_ms:
            results[algorithm].update(
                mapper_ms_median=round(float(np.median(prediction_ms)), 4),
                mapper_ms_p95=round(float(np.percentile(prediction_ms, 95)), 4),
            )
    return results


class RuntimeMetrics:
    def __init__(self):
        self.samples = deque(maxlen=240)

    def record(self, observation, now):
        self.samples.append((observation.fps, observation.processing_ms,
                             max(0, now - observation.timestamp) * 1000,
                             observation.features is not None, observation.latency_ms,
                             observation.capture_fps if observation.capture_fps is not None else np.nan))

    def values(self):
        if not self.samples:
            return {}
        fps, processing, delivery, valid, worker_latency, capture = np.array(self.samples).T
        values = {
            "fps_median": round(float(np.median(fps)), 1),
            "processing_ms_median": round(float(np.median(processing)), 1),
            "processing_ms_p95": round(float(np.percentile(processing, 95)), 1),
            "capture_to_worker_ms_p95": round(float(np.percentile(worker_latency, 95)), 1),
            "capture_to_ui_ms_p95": round(float(np.percentile(delivery, 95)), 1),
            "valid_frames_pct": round(float(np.mean(valid) * 100), 1),
        }
        measured_capture = capture[np.isfinite(capture)]
        if measured_capture.size:
            values["capture_fps_median"] = round(float(np.median(measured_capture)), 1)
            values["capture_fps_p10"] = round(float(np.percentile(measured_capture, 10)), 1)
        return values


class CameraCheck:
    duration = 6.0

    def __init__(self, now):
        self.started = now
        self.runtime = RuntimeMetrics()
        self.statuses = Counter()
        self.frame_size = None
        self.last_capture = None
        self.frame_count = 0
        self.max_gap_ms = 0.0

    def record(self, observation, now):
        self.runtime.record(observation, now)
        self.statuses[observation.message] += 1
        self.frame_size = observation.capture_size or self.frame_size
        self.frame_count += 1
        if self.last_capture is not None:
            self.max_gap_ms = max(self.max_gap_ms, 1000 * (observation.timestamp - self.last_capture))
        self.last_capture = observation.timestamp

    def report(self, now):
        elapsed = max(.01, now - self.started)
        result = self.runtime.values()
        return {
            "source": "camera_diagnostic", "seconds": round(elapsed, 2),
            "frames": self.frame_count, "delivered_fps": round(self.frame_count / elapsed, 1),
            "capture_size": self.frame_size, "longest_gap_ms": round(self.max_gap_ms, 1),
            "frame_status_counts": dict(self.statuses.most_common()), **result,
        }


def synthetic_fixture():
    rng = np.random.default_rng(42)
    training_targets = [(x, y) for y in (.08, .50, .92) for x in (.08, .50, .92)]
    check_targets = [(x, y) for y in (.25, .75) for x in (.25, .75)]

    def make_point(target, pose, index, session):
        x, y = np.array(target) - .5
        shift = .13 if pose == "head_shift" else 0
        features = []
        for _ in range(18):
            yaw, pitch, roll = rng.normal((shift, .4 * shift, 0), (.04, .03, .025))
            sample = np.array([
                .5 + .31*x + .18*yaw + .12*x*y, .5 + .23*y + .17*pitch + .09*x*x,
                .5 + .32*x + .23*yaw, .5 + .24*y + .20*pitch,
                yaw, pitch, roll, .50 + .18*yaw, .50 + .13*pitch, .23 + .20*roll,
            ])
            features.append(sample + rng.normal(0, .002, 10))
        return Point(target, np.asarray(features), f"{session}-{index}", session, pose)

    training = [make_point(xy, "normal", i, "train") for i, xy in enumerate(training_targets)]
    checks = [
        make_point(xy, pose, i, pose)
        for pose in ("normal", "head_shift")
        for i, xy in enumerate(check_targets)
    ]
    return training, checks


def main():
    parser = argparse.ArgumentParser(description="Сравнение моделей AAAMoiGlaza")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--synthetic", action="store_true",
                         help="воспроизводимые искусственные признаки без камеры")
    sources.add_argument("--camera", type=int, help="индекс камеры начиная с нуля")
    sources.add_argument("--fixture", help="видео для замера скорости обработки")
    parser.add_argument("--annotations", type=Path,
                        help="JSON с целями по диапазонам кадров для --fixture")
    parser.add_argument("--output", type=Path, help="Сохранить отчёт JSON")
    parser.add_argument("--stable-fps", action="store_true", help="при замере камеры проверить режим высокой частоты")
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 60:
        parser.error("--seconds должно быть в диапазоне от 1 до 60")
    if args.annotations and not args.fixture:
        parser.error("--annotations требует --fixture")
    if args.synthetic:
        training, checks = synthetic_fixture()
        report = {"source": "synthetic", "screen_size": (1920, 1080),
                  "algorithms": algorithms(training, checks, (1920, 1080))}
    elif args.fixture:
        if args.annotations:
            try:
                annotations = read_fixture_annotations(args.annotations)
                report = fixture_performance(args.fixture, args.seconds, annotations=annotations)
            except (OSError, ValueError) as error:
                report = {"source": "fixture", "error": str(error)}
        else:
            report = fixture_performance(args.fixture, args.seconds)
    else:
        report = camera_performance(args.camera, args.seconds, stable_fps=args.stable_fps)
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return int(bool(report.get("error")))


def read_fixture_annotations(path):
    """Validate half-open, zero-based frame intervals for independent static targets."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Аннотация должна быть объектом JSON")
    size = raw.get("screen_size")
    if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError("screen_size должен содержать ширину и высоту экрана")
    blocks = raw.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("blocks должен содержать интервалы целей")
    normalized = []
    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("Ожидался объект интервала")
        kind, start, stop, xy = (block.get(key) for key in ("kind", "start", "stop", "xy"))
        pose = block.get("pose", "normal")
        if (kind not in ("train", "check") or type(start) is not int or type(stop) is not int
                or not 0 <= start < stop or not isinstance(pose, str) or not pose
                or not isinstance(xy, list) or len(xy) != 2
                or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in xy)):
            raise ValueError("Некорректный интервал фиксации")
        normalized.append((start, stop, kind, pose, xy))
    normalized.sort(key=lambda block: block[0])
    if any(first[1] > second[0] for first, second in zip(normalized, normalized[1:])):
        raise ValueError("Интервалы фиксаций пересекаются")
    if {block[2] for block in normalized} != {"train", "check"}:
        raise ValueError("Нужны независимые интервалы train и check")
    if max(block[1] for block in normalized if block[2] == "train") > min(
            block[0] for block in normalized if block[2] == "check"):
        raise ValueError("Сначала должны идти все обучающие интервалы")
    training_targets = {tuple(xy) for _, _, kind, _, xy in normalized if kind == "train"}
    if any(tuple(xy) in training_targets for _, _, kind, _, xy in normalized if kind == "check"):
        raise ValueError("Контрольные координаты должны отличаться от калибровочных")
    return size, normalized


def fixture_performance(path, seconds, *, annotations=None):
    import psutil

    from .replay_video import replay_video

    process = psutil.Process()
    process.cpu_percent()
    blocks = annotations[1] if annotations else ()
    features = [[] for _ in blocks]
    delivered = Counter()
    block_index = 0
    rss_peak = 0

    def collect(index, observation):
        nonlocal block_index, rss_peak
        if index % 20 == 0:
            rss_peak = max(rss_peak, process.memory_info().rss)
        if not blocks:
            return
        while index >= blocks[block_index][1]:
            block_index += 1
        if index >= blocks[block_index][0]:
            delivered[block_index] += 1
            if (observation.features is not None and np.isfinite(observation.quality)
                    and observation.quality >= .58 and not any(observation.eye_closed)):
                features[block_index].append(observation.features)

    try:
        report = (replay_video(path, limit=blocks[-1][1], on_frame=collect) if blocks
                  else replay_video(path, seconds=seconds, on_frame=collect))
    except (OSError, RuntimeError, ValueError) as error:
        return {"source": "fixture", "error": str(error)}
    report.update(
        valid_frames=report["usable_frames"], valid_frames_pct=round(report["usable_ratio"] * 100, 1),
        uncapped_fps=report["decode_and_processing_fps"], processing_ms_median=report["processing_ms_p50"],
        cpu_pct_process=process.cpu_percent(), rss_mib=round(process.memory_info().rss / 1024**2, 1),
        rss_sampled_peak_mib=round(rss_peak / 1024**2, 1),
    )
    if annotations:
        size, _ = annotations
        partitions = {"train": [], "check": []}
        expected = Counter()
        frame_counts = defaultdict(lambda: {"expected": 0, "delivered": 0, "valid": 0})
        for index, (start, stop, kind, pose, xy) in enumerate(blocks):
            samples = features[index]
            if kind == "check":
                expected[pose] += 1
                counts = frame_counts[pose]
                counts["expected"] += stop - start
                counts["delivered"] += delivered[index]
                counts["valid"] += len(samples)
            # Use the same minimum number of valid frames as the live check.
            if len(samples) >= 6:
                partitions[kind].append(Point(xy, np.asarray(samples), f"{kind}-{index}", kind, pose))
        training, checks = partitions["train"], partitions["check"]
        report.update(
            screen_size=size, expected_per_pose=dict(expected), frame_counts=dict(frame_counts),
            coverage={pose: sum(point.pose == pose for point in checks) for pose in expected},
            training_coverage={"observed": len(training), "expected": sum(block[2] == "train" for block in blocks)},
            video_complete=report["frames"] == blocks[-1][1],
        )
        if training:
            report["algorithms"] = algorithms(training, checks, size, expected_per_pose=expected)
        else:
            report["error"] = "В записи нет пригодных обучающих фиксаций"
    return report


def camera_performance(index, seconds, *, stable_fps=False):
    import psutil
    from PyQt6.QtCore import QCoreApplication

    from .vision import Camera

    app = QCoreApplication.instance() or QCoreApplication([])
    worker = Camera(index, stable_fps=True) if stable_fps else Camera(index)
    process = psutil.Process()
    runtime = RuntimeMetrics()
    started = time.monotonic()
    started_measuring = None
    last_frame = -1.
    worker.start()
    try:
        while worker.isRunning():
            app.processEvents()
            now = time.monotonic()
            current = worker.snapshot()
            if current and current.timestamp > last_frame:
                if started_measuring is None:
                    started_measuring = now
                    process.cpu_percent()
                last_frame = current.timestamp
                runtime.record(current, now)
            if now - (started_measuring or started) >= (seconds if started_measuring else 18.0):
                break
            time.sleep(.005)
    finally:
        cpu = process.cpu_percent()
        rss = process.memory_info().rss
        worker.stop()
        worker.wait()
    if started_measuring is None:
        return {"source": "camera", "error": worker.error or "Камера не доставила кадры"}
    return {
        "source": "camera", "frames": len(runtime.samples), "startup_seconds": round(started_measuring - started, 2),
        "fps_control": worker.fps_control_status, "fps_control_mode": worker.fps_control_mode,
        **runtime.values(), "cpu_pct_process": cpu, "rss_mib": round(rss / 1024**2, 1),
    }


if __name__ == "__main__":
    raise SystemExit(main())
