"""Adaptive fixation collection with fresh checks after each model change."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import replace
from statistics import median
import time
from uuid import uuid4

import numpy as np

from .models import GazeModel, Point, Profile, evaluate, fit, keyboard_geometry


_GRID = (
    (.50, .50), (.10, .12), (.90, .86), (.90, .12), (.10, .86),
    (.50, .12), (.10, .50), (.90, .50), (.50, .86),
)
_POSE_GUIDES = {
    (.44, .54): ("left", "Если удобно, слегка поверни голову влево и смотри на точку"),
    (.56, .54): ("right", "Если удобно, слегка поверни голову вправо и смотри на точку"),
    (.50, .64): ("farther", "Если удобно, сядь чуть дальше и смотри на точку"),
}
_GAME_ROUTE = (
    (.50, .50), (.50, .12), (.10, .12), (.10, .50), (.10, .86),
    (.50, .86), (.90, .86), (.90, .50), (.90, .12),
)
_FIXATION_CUE = "Смотри на точку и моргай как обычно"
_FIRST_CHECK = ((.24, .26), (.76, .25), (.74, .73), (.26, .72), (.51, .38))
_CHECK_POOL = (
    (.19, .22), (.81, .80), (.81, .21), (.20, .79), (.48, .57),
    (.15, .16), (.85, .84), (.85, .15), (.15, .84), (.54, .62),
    (.30, .30), (.68, .68), (.69, .31), (.29, .67), (.48, .32),
)
_PRACTICE_TARGETS = (
    (.33, .18), (.70, .83), (.66, .18), (.33, .83), (.35, .50), (.65, .50),
    (.44, .24), (.61, .76), (.61, .23), (.42, .76), (.23, .48), (.77, .49),
)
_TIMING_GRACE = .42
_POSE_GRACE = 1.05
_STABLE_SECONDS = .72
_MIN_SAMPLES = 7
_FIXATION_TIMEOUT = 8.
_MAX_POINT_RETRIES = 1
_MIN_QUALITY = .56
_MAX_REFINEMENTS = 2
_MIN_SEPARATION = .047
_SLOW_FPS = 9.
_REST_SECONDS = 2.5
_STABILITY = np.array([.026, .012, .026, .012, .064, .062, .067, .019, .019, .018])
_CAPTURE_HINTS = {
    "no_frames": "От камеры нет кадров. Проверь подключение и разрешение доступа.",
    "low_fps": "Камера передаёт слишком мало кадров. Добавь свет спереди или попробуй другую камеру.",
    "face_gaps": "Глаза часто пропадали из кадра. Подвинься ближе и проверь свет на экране настройки.",
    "blink_gaps": "Для проверки не хватило кадров с открытыми глазами. Можно отдохнуть и вернуться позже.",
    "unstable_fixation": "Камера видит лицо, но оценка взгляда прыгает. Попробуй изменить положение камеры.",
}


def _separate(candidates, excluded, limit):
    results = []
    for candidate in candidates:
        if all(np.hypot(candidate[0] - x, candidate[1] - y) >= _MIN_SEPARATION
               for x, y in (*excluded, *results)):
            results.append(candidate)
            if len(results) >= limit:
                break
    return results


def _near(xy):
    offsets = (
        (-.11, 0), (.11, 0), (0, -.10), (0, .10), (-.09, -.09),
        (.09, .09), (.09, -.09), (-.09, .09), (-.15, -.03), (.15, .03),
    )
    return [tuple(np.clip(np.add(xy, offset), (.08, .10), (.92, .88))) for offset in offsets]


def _covers(points):
    return len({(point.xy[0] > .5, point.xy[1] > .5) for point in points})


def stable_fixation_frames(rows, *, min_frames=_MIN_SAMPLES):
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or len(rows) < min_frames or not np.isfinite(rows).all():
        return None
    limits = _STABILITY if rows.shape[1] == len(_STABILITY) else .035
    center = np.median(rows, axis=0)
    clean = rows[np.all(np.abs(rows - center) <= limits, axis=1)]
    if len(clean) < max(min_frames, .78 * len(rows)):
        return None
    spread = np.ptp(np.percentile(clean, (15, 85), axis=0), axis=0)
    return clean if np.all(spread <= limits) else None


class Calibration:
    """Run training and held-out verification one visible target at a time."""

    def __init__(
        self, screen_size, algorithm="ridge", baseline=None, targets=None,
        *, _mode="full", _confirmed=(), _region=None, _keyboard=None,
    ):
        self.screen_size = tuple(screen_size)
        self.algorithm = algorithm
        self.baseline: Profile | None = baseline
        self.mode = _mode
        self.keyboard_bounds, self.keyboard_key_size = _keyboard if _keyboard else (None, None)
        self.session = uuid4().hex
        self.training: list[Point] = []
        self.verification: list[Point] = []
        self.model: GazeModel | None = None
        self.report: dict = {}
        self.round_reports: list[dict] = []
        self.failure_reason = ""
        self.game = None
        self.status = "collecting"
        self.executor = None
        self.pending_fit = None
        self.role = "train"
        self.progress = 0.
        self.message = _FIXATION_CUE
        self.started_at: float | None = None
        self.elapsed_seconds = 0.
        self.completed = 0
        self._region = _region
        self._phase_points: list[Point] = []
        self._phase_targets = deque(targets if targets is not None else (*_GRID, *_POSE_GUIDES))
        self._pose_guides = _POSE_GUIDES if targets is None and _mode == "full" else {}
        self._target_since: float | None = None
        self._last_frame: float | None = None
        self._last_timestamp: float | None = None
        self._window: deque = deque(maxlen=120)
        self._frame_steps: deque[float] = deque(maxlen=90)
        self._camera_rates: deque[float] = deque(maxlen=45)
        self._counts = Counter()
        self._point_counts = Counter()
        self._phase_counts: list[dict] = []
        self._phase_goal = len(self._phase_targets)
        self._gap = False
        self._paused_at: float | None = None
        self._rest_until: float | None = None
        self._pause_seconds = 0.
        self._camera_message = ""
        self._attempt = 0
        self._refinements = 0
        self._used_check_points: list[tuple[float, float]] = []
        self._pending_retry = None
        self._manual_retries = 0
        self._next_target()
        if _mode == "personalize" and _confirmed:
            self.training.extend(_confirmed)
            self._candidate_ready()

    @classmethod
    def quick(cls, screen_size, algorithm, baseline=None):
        return cls(screen_size, algorithm, baseline, targets=_GRID)

    @classmethod
    def for_game(cls, screen_size, algorithm, game, baseline=None):
        if game not in ("firefly", "comet"):
            raise ValueError("Для калибровки доступны Светлячок и Комета.")
        route = _GAME_ROUTE if game == "comet" else _GRID
        run = cls(screen_size, algorithm, baseline, targets=route)
        run.game = game
        return run

    @classmethod
    def from_training(cls, screen_size, algorithm, points):
        points = tuple(points)
        if len({point.xy for point in points}) < 6 or _covers(points) < 3:
            raise ValueError("Для первого профиля нужны шесть подтверждённых целей в трёх областях экрана.")
        run = cls(screen_size, algorithm, targets=())
        run.training.extend(points)
        run._candidate_ready()
        return run

    @classmethod
    def for_keyboard(cls, screen_size, algorithm, bounds, baseline=None, *, key_size=None):
        bounds, keys = keyboard_geometry(bounds, key_size)
        left, top, width, height = bounds
        targets = tuple((left + x * width, top + y * height) for x, y in _GRID)
        return cls(screen_size, algorithm, baseline, targets, _mode="keyboard", _keyboard=(bounds, keys))

    @classmethod
    def repair(cls, screen_size, baseline, xy):
        cls._require_screen_profile(baseline)
        if len(baseline.model.repairs) >= 6:
            raise ValueError("Накопилось несколько уточнений. Пройди полную калибровку.")
        used = [point.xy for point in (*baseline.training, *baseline.verification)]
        targets = _separate(_near(xy), used, 3)
        if len(targets) < 2:
            raise ValueError("В этой области уже много меток. Лучше пройти полную калибровку.")
        return cls(screen_size, baseline.model.algorithm, baseline, targets, _mode="repair", _region=xy)

    @classmethod
    def drift(cls, screen_size, baseline):
        cls._require_screen_profile(baseline)
        # This center sample is explicitly labelled by the user. Startup
        # never applies a correction to an inferred, unconfirmed fixation.
        return cls(screen_size, baseline.model.algorithm, baseline, ((.50, .50),), _mode="drift")

    @classmethod
    def personalize(cls, screen_size, baseline, points=None):
        cls._require_screen_profile(baseline)
        if points is None:
            used = [point.xy for point in (*baseline.training, *baseline.verification)]
            targets = _separate(_PRACTICE_TARGETS, used, 6)
            quadrants = {(x > .5, y > .5) for x, y in targets}
            if len(targets) < 4 or len(quadrants) < 3:
                raise ValueError("Для новой серии точек лучше пройти полную калибровку.")
            return cls(screen_size, baseline.model.algorithm, baseline, targets, _mode="personalize")
        points = tuple(points)
        if len(points) < 4 or _covers(points) < 3 or len({point.xy for point in points}) < 4:
            raise ValueError("Нужны хотя бы четыре подтверждённые цели в трёх областях экрана.")
        protected = {(point.session, point.identifier) for point in baseline.verification}
        if any((point.session, point.identifier) in protected for point in points):
            raise ValueError("Контрольные метки нельзя передавать на обучение.")
        return cls(
            screen_size, baseline.model.algorithm, baseline, (),
            _mode="personalize", _confirmed=points[-16:],
        )

    @staticmethod
    def _require_screen_profile(profile):
        if profile.keyboard_bounds is not None:
            raise ValueError("Этот профиль настроен на область клавиш. Положение клавиатуры уточняется её собственной калибровкой.")

    def _to_local(self, xy):
        if self.keyboard_bounds is None:
            return xy
        left, top, width, height = self.keyboard_bounds
        return (xy[0] - left) / width, (xy[1] - top) / height

    def _to_screen(self, xy):
        if self.keyboard_bounds is None:
            return xy
        left, top, width, height = self.keyboard_bounds
        return left + xy[0] * width, top + xy[1] * height

    def _score(self, points):
        if self.keyboard_key_size is None:
            return evaluate(self.model, points, self.screen_size)
        hit_box = tuple(dimension / 2 for dimension in self.keyboard_key_size)
        return evaluate(self.model, points, self.screen_size, hit_box=hit_box)

    @property
    def target(self):
        return None if self.paused else self._target

    @property
    def paused(self):
        return self._paused_at is not None

    @property
    def observed_fps(self):
        if len(self._frame_steps) >= 3:
            return 1. / median(self._frame_steps)
        if self._camera_rates:
            return float(median(self._camera_rates))
        return None

    @property
    def progress_text(self):
        if self.paused:
            return "Пауза · пробел или щелчок, чтобы продолжить"
        title = {"train": "Сбор", "check": "Проверка", "repeat": "Повтор в центре"}.get(self.role, "")
        index = min(self._phase_goal, len(self._phase_points) + (self._target is not None))
        if not title:
            return ""
        fps = self.observed_fps
        gentle = " · медленная камера" if fps is not None and fps < _SLOW_FPS else ""
        return f"{title} {index}/{self._phase_goal} · круг {self._refinements + 1}{gentle}"

    @property
    def diagnostics(self):
        phases = list(self._phase_counts)
        if self.role in {"train", "check", "repeat"} and self._target is not None:
            phases.append(self._phase_status())
        fps = self.observed_fps
        paused_for = self._pause_seconds
        if self.paused and self.started_at is not None:
            paused_for += max(0., self.started_at + self.elapsed_seconds - self._paused_at)
        return {
            "observed_fps": round(fps, 1) if fps is not None else None,
            "camera_fps": round(float(median(self._camera_rates)), 1) if self._camera_rates else None,
            "counts": dict(self._counts),
            "phases": phases,
            "active_seconds": round(max(0., self.elapsed_seconds - paused_for), 2),
            "paused_seconds": round(paused_for, 2),
            "camera_message": self._camera_message,
        }

    def _phase_status(self):
        return {
            "round": self._refinements + 1, "phase": self.role,
            "collected": len(self._phase_points), "expected": self._phase_goal,
        }

    def _next_target(self):
        self._target = self._phase_targets.popleft() if self._phase_targets else None
        self._target_since = self._last_timestamp
        self._window.clear()
        self._last_frame = None
        self._gap = False
        self._point_counts.clear()
        self._attempt = 0
        self.progress = 0.
        if self.target is not None:
            self.message = self._target_cue()[1]

    def toggle_pause(self, timestamp=None):
        if self.status != "collecting":
            return
        now = time.monotonic() if timestamp is None else timestamp
        if self.paused:
            self._resume(now)
        else:
            self._pause(now)

    @property
    def can_retry(self):
        return self.status == "failed" and self._manual_retries < 2 and (
            self._pending_retry is not None
            or (
                self.mode in {"full", "keyboard"}
                and self.failure_reason in {"spatial_accuracy", "unstable"}
                and bool(self.verification) and bool(self.report.get("errors_px"))
            )
        )

    def retry(self, timestamp=None):
        """Resume unfinished points, or add nearby labels and use all-new checks."""
        if not self.can_retry:
            return False
        now = time.monotonic() if timestamp is None else timestamp
        self.started_at = now - self.elapsed_seconds
        self._last_timestamp = now
        self._manual_retries += 1
        self.status = "collecting"
        self.failure_reason = ""
        if self._pending_retry:
            self.role, targets = self._pending_retry
            self._phase_targets = deque(targets)
            self._pending_retry = None
            self._next_target()
        else:
            self._refine()
        # During another camera preflight no target is visible yet.
        self._target_since = None
        return self.status == "collecting"

    def _pause(self, now, duration=None):
        self._paused_at = now
        self._rest_until = now + duration if duration is not None else None
        self._counts["rests"] += 1
        self._window.clear()
        self._gap = False
        self._last_frame = None
        self.progress = 0.
        self.message = (
            "Дай глазам отдохнуть. Калибровка скоро продолжится."
            if duration is not None else "Дай глазам отдохнуть. Продолжи, когда будешь готов."
        )

    def _resume(self, now):
        self._pause_seconds += max(0., now - self._paused_at)
        self._paused_at = None
        self._rest_until = None
        self._target_since = now
        self._point_counts.clear()
        self.message = self._target_cue()[1]

    def _target_cue(self):
        if self.role == "train":
            return self._pose_guides.get(self.target, ("", _FIXATION_CUE))
        return "", "Сядь как обычно, смотри на точку и моргай свободно"

    def tick(self, timestamp=None):
        """Advance wall-clock time even when the camera delivers no frames."""
        now = time.monotonic() if timestamp is None else timestamp
        if self.status != "collecting":
            return
        if self.pending_fit is not None:
            if not self.pending_fit.done():
                return
            pending, self.pending_fit = self.pending_fit, None
            try:
                self.model = pending.result()
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                self.failure_reason = "model_fit"
                self._finish(False, "Не удалось построить модель. Попробуй другую серию точек.")
                return
            self._start_checks()
            self._target_since = now
        if self.started_at is None:
            self.started_at = now
        self.elapsed_seconds = max(self.elapsed_seconds, now - self.started_at)
        if self.paused:
            if self._rest_until is not None and now >= self._rest_until:
                self._resume(now)
            return
        if self._target_since is None:
            self._target_since = now
        if now - self._target_since < _FIXATION_TIMEOUT:
            return
        reason = self._capture_problem(now)
        fps = self.observed_fps
        if self._attempt >= _MAX_POINT_RETRIES or reason == "no_frames" or (fps is not None and fps < 3.):
            self.failure_reason = reason
            self._finish(False, _CAPTURE_HINTS[reason])
            return
        self._attempt += 1
        self._counts["extensions"] += 1
        self._target_since = now
        self._window.clear()
        self.progress = 0.
        self.message = _CAPTURE_HINTS[reason]

    def _capture_problem(self, now):
        counts = self._point_counts
        if not counts["delivered"] or self._last_timestamp is None or now - self._last_timestamp > 1.25:
            return "no_frames"
        fps = self.observed_fps
        if fps is not None and fps < 5.:
            return "low_fps"
        if counts["blink"] > max(counts["missing"], counts["valid"] / 2.):
            return "blink_gaps"
        if counts["missing"] > max(2, counts["valid"] / 2.):
            return "face_gaps"
        return "unstable_fixation"

    def _count(self, field):
        self._counts[field] += 1
        self._point_counts[field] += 1

    def consume(self, features, quality, timestamp, blink=False, *, camera_message="", fps=None):
        if self.status != "collecting":
            return
        if not np.isfinite(timestamp):
            return
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            return
        if self._last_timestamp is not None:
            interval = timestamp - self._last_timestamp
            if .01 <= interval <= 2.:
                self._frame_steps.append(interval)
        if fps is not None and np.isfinite(fps) and fps > 0.:
            self._camera_rates.append(fps)
        self._last_timestamp = timestamp
        if not self.paused:
            self._count("delivered")
        self.tick(timestamp)
        if self.status != "collecting" or self.target is None:
            return
        grace = _POSE_GRACE if self._target_cue()[0] else _TIMING_GRACE
        if timestamp - self._target_since < grace:
            self._count("settling")
            return
        if blink:
            self._count("blink")
            self._gap = True
            return
        if features is None or not np.isfinite(quality) or quality < _MIN_QUALITY:
            self._count("missing")
            if camera_message:
                self._camera_message = camera_message
            self._gap = True
            if self._last_frame is None or timestamp - self._last_frame > .70:
                self.message = camera_message or "Проверь, что камера видит оба глаза"
            return
        features = np.asarray(features, dtype=float)
        if features.shape != (10,) or not np.isfinite(features).all():
            self._count("missing")
            self._gap = True
            return
        self._count("valid")
        step = median(self._frame_steps) if self._frame_steps else 1. / 30.
        interval = timestamp - self._last_frame if self._last_frame is not None else 0.
        if interval > min(.85, max(.42, 2.6 * step)):
            self._window.clear()
        evidence = min(interval, 1.25 * step) if self._window and not self._gap else 0.
        self._gap = False
        self._last_frame = timestamp
        self._window.append((timestamp, features, evidence))
        while len(self._window) > 1 and timestamp - self._window[0][0] > 3.0:
            self._window.popleft()
        span = sum(entry[2] for entry in self._window) - self._window[0][2]
        while len(self._window) > _MIN_SAMPLES and span - self._window[1][2] >= _STABLE_SECONDS:
            self._window.popleft()
            span -= self._window[0][2]
        rows = np.array([row for _, row, _ in self._window])
        self.progress = min(1., span / _STABLE_SECONDS, len(rows) / _MIN_SAMPLES)
        self.message = self._target_cue()[1]
        if span >= _STABLE_SECONDS and len(rows) >= _MIN_SAMPLES:
            clean = stable_fixation_frames(rows)
            if clean is not None:
                self._capture(clean)
            else:
                # Keep the moving window after a brief detector jump. A
                # single noisy frame must not restart a slow camera's streak.
                self._count("unstable_windows")
                self.progress = .5
                self.message = "Дай взгляду остановиться на точке. Моргай свободно."

    def _capture(self, frames):
        point = Point(
            self.target, frames, str(self.completed + 1), self.session, self._target_cue()[0],
        )
        self._phase_points.append(point)
        self.completed += 1
        self._next_target()
        if self.target is not None:
            if self.observed_fps is not None and self.observed_fps < _SLOW_FPS and self.completed % 6 == 0:
                self._pause(self._last_timestamp, _REST_SECONDS)
            return
        self._phase_counts.append(self._phase_status())
        if self.role == "train":
            self.training.extend(self._phase_points)
            self._candidate_ready()
        elif self.role == "repeat":
            self._review_repeat()
        else:
            self._review()

    def _candidate_ready(self):
        self._phase_points = []
        base = self.baseline
        try:
            if self.mode == "drift":
                point = self.training[-1]
                offset = point.xy - base.model.predict_many(point.median, clipped=False)[0]
                bias = np.asarray(base.model.bias) + offset
                if np.any(np.abs(offset) > .12) or np.any(np.abs(bias) > .16):
                    self.failure_reason = "large_drift"
                    self._finish(False, "Взгляд сместился слишком далеко для быстрой поправки центра.")
                    return
                self.model = base.model.shifted(offset)
            elif self.mode == "repair":
                predicted = base.model.predict_many([point.median for point in self.training])
                offset = np.median(np.array([point.xy for point in self.training]) - predicted, axis=0)
                if np.any(np.abs(offset) > .14):
                    self.failure_reason = "large_drift"
                    self._finish(False, "В этой области слишком большое смещение для локальной поправки.")
                    return
                center = np.clip(self._region - offset, 0., 1.)
                self.model = base.model.repaired(center, offset)
            elif self.executor is not None:
                self.pending_fit = self.executor.submit(fit, self._fit_points(), self.algorithm)
                self.message = "Обучаю персональную модель…"
                return
            else:
                self.model = fit(self._fit_points(), self.algorithm)
        except (ValueError, np.linalg.LinAlgError):
            self.failure_reason = "model_fit"
            self._finish(False, "Из собранных точек не получилась устойчивая оценка взгляда.")
            return
        self._start_checks()

    def _start_checks(self):
        self.role = "check"
        self.message = "Проверим, как взгляд попадает в новые точки"
        self._phase_targets = deque(self._check_targets())
        self._phase_goal = len(self._phase_targets)
        self._next_target()
        if self._target is None:
            self.failure_reason = "insufficient_checks"
            self._finish(False, "Не удалось подобрать контрольные точки.")

    def _fit_points(self):
        if self.mode in {"repair", "personalize"}:
            base = self.baseline.training
            # Retain the original screen coverage and bound later additions
            # so a frequently practiced region cannot grow without limit.
            return (*base[:15], *(*base[15:], *self.training)[-30:])
        if self.mode == "drift":
            return self.baseline.training
        return tuple(self.training)

    def _check_targets(self):
        occupied = self._used_check_points + [point.xy for point in self._fit_points()]
        if self.baseline is not None:
            occupied.extend(point.xy for point in self.baseline.verification)
        if self.mode == "drift":
            occupied.append((.50, .50))
        occupied = [self._to_local(xy) for xy in occupied]
        remaining = list(_FIRST_CHECK + _CHECK_POOL)
        if self._region is not None:
            remaining = (
                _near(self._to_local(self._region))[2:] + remaining
            )
        candidates = _separate(remaining, occupied, len(remaining))
        # Fill the quadrants before spending extra checks on a weak region.
        chosen = []
        for right, bottom in ((False, False), (True, True), (True, False), (False, True)):
            for xy in candidates:
                if (xy[0] > .5, xy[1] > .5) == (right, bottom):
                    chosen.append(xy)
                    break
        extras = [xy for xy in candidates if xy not in chosen]
        return [self._to_screen(xy) for xy in chosen + extras[:(1 if self.mode in {"full", "keyboard"} else 3)]]

    def _review(self):
        self.verification = self._phase_points
        self._used_check_points.extend(point.xy for point in self.verification)
        quadrants = {(x > .5, y > .5) for x, y in map(self._to_local, (p.xy for p in self.verification))}
        required_quadrants = 4 if self.mode == "keyboard" else 3
        if len(self.verification) < 4 or len(quadrants) < required_quadrants:
            self.failure_reason = "insufficient_checks"
            self._finish(False, "Не хватило независимых точек для проверки.")
            return
        self.report = self._score(self.verification)
        self.round_reports.append(self.report)
        self.report["seconds"] = self.elapsed_seconds
        self.report["rounds"] = len(self.round_reports)
        acceptable = (
            self._passes_keyboard_check(self.report) if self.mode == "keyboard"
            else self._passes_fine_check(self.report)
        )
        if self.mode not in {"full", "keyboard"}:
            self._review_update(acceptable)
            return
        if acceptable:
            self.role = "repeat"
            self._phase_points = []
            self._phase_targets = deque((self._to_screen((.50, .50)),))
            self._phase_goal = 1
            self._next_target()
            return
        if self.mode == "keyboard":
            unstable = self.report["jitter_box_radii"] > .95
            distant = self.report["mean_box_radii"] > 2.2 or self.report["p95_box_radii"] > 4.
            max_refinements = 1
        else:
            unstable = self.report["jitter_normalized"] > .075
            distant = self.report["mean_normalized"] > .17 or self.report["p95_normalized"] > .26
            max_refinements = _MAX_REFINEMENTS
        if unstable:
            self.failure_reason = "unstable"
            self._finish(False, "На контрольных точках положение взгляда сильно скачет. Проверь свет и расстояние до камеры.")
            return
        if distant or self._refinements >= max_refinements:
            self.failure_reason = "spatial_accuracy"
            self._finish(False, "Камера видит взгляд, но его положение не совпало с контрольными точками. Проверь измерения в лаборатории.")
            return
        self._refine()

    @staticmethod
    def _passes_fine_check(report):
        return (
            report["count"] >= 5
            and report["mean_normalized"] <= .065
            and report["p95_normalized"] <= .115
            and report["hit_rate"] >= .80
            and report["jitter_normalized"] <= .042
        )

    @staticmethod
    def _passes_keyboard_check(report):
        return (
            report["count"] >= 5
            and report["hit_rate"] >= .80
            and report["mean_box_radii"] <= .72
            and report["p95_box_radii"] <= 1.40
            and report["jitter_box_radii"] <= .50
        )

    def _review_repeat(self):
        repeat = self._score(self._phase_points)
        self.report["seconds"] = self.elapsed_seconds
        self.report["repeat_center_error_px"] = repeat["mean_px"]
        self.report["repeat_center_jitter_px"] = repeat["jitter_px"]
        if self.mode == "keyboard":
            self.report["repeat_center_error_box_radii"] = repeat["mean_box_radii"]
            self.report["repeat_center_jitter_box_radii"] = repeat["jitter_box_radii"]
            stable = repeat["hit_rate"] == 1. and repeat["jitter_box_radii"] <= .50
        else:
            stable = repeat["hit_rate"] == 1. and repeat["jitter_normalized"] <= .042
        if not stable:
            self.failure_reason = "repeat_center"
        self._finish(
            stable, "Калибровка готова" if stable else
            "Взгляд сместился к концу проверки. Проверь, устойчиво ли стоит камера.",
        )

    def _review_update(self, acceptable):
        base = self.baseline
        current = evaluate(base.model, self.verification, self.screen_size)
        self.report["previous_mean_px"] = current["mean_px"]
        self.report["previous_p95_px"] = current["p95_px"]
        protected_points = base.verification
        if self.mode == "repair":
            protected_points = tuple(
                point for point in protected_points
                if np.linalg.norm(np.subtract(point.xy, self._region)) > .28
            )
        # If today's drift is genuine, yesterday's features give an
        # obsolete center reference. A shift still has to improve today's
        # global held-out check. Refit models must protect both cohorts.
        preserves_prior = True
        if self.mode != "drift" and protected_points:
            protected = evaluate(base.model, protected_points, self.screen_size)
            protected_new = evaluate(self.model, protected_points, self.screen_size)
            preserves_prior = (
                protected_new["mean_px"] <= 1.10 * protected["mean_px"] + 5.
                and protected_new["p95_px"] <= 1.15 * protected["p95_px"] + 8.
            )
        improves = (
            self.report["mean_px"] + 2. <= .95 * current["mean_px"]
            and self.report["p95_px"] <= current["p95_px"] + 4.
            and self.report["hit_rate"] >= current["hit_rate"]
        )
        if self.mode == "repair":
            improves = self._repair_improves(current)
        accept = acceptable and improves and preserves_prior
        if not accept:
            self.failure_reason = "update_rejected"
        self._finish(
            accept, "Изменение прошло проверку" if accept
            else "Точность не улучшилась. Сохранена прежняя настройка.",
        )

    def _repair_improves(self, current):
        controls = np.array([point.xy for point in self.verification])
        near = np.linalg.norm(controls - self._region, axis=1) <= .26
        if near.sum() < 2 or (~near).sum() < 2:
            return False
        before = np.array(current["errors_px"])
        after = np.array(self.report["errors_px"])
        self.report["local_mean_px"] = float(after[near].mean())
        self.report["previous_local_mean_px"] = float(before[near].mean())
        self.report["other_regions_mean_px"] = float(after[~near].mean())
        self.report["previous_other_regions_mean_px"] = float(before[~near].mean())
        return (
            after[near].mean() + 2. <= .90 * before[near].mean()
            and after[~near].mean() <= 1.05 * before[~near].mean() + 4.
            and after[~near].max() <= 1.10 * before[~near].max() + 6.
            and self.report["p95_px"] <= current["p95_px"] + 5.
            and self.report["hit_rate"] >= current["hit_rate"]
        )

    def _refine(self):
        rank = np.argsort(self.report["errors_px"])[::-1]
        weak = [self.verification[i].xy for i in rank[:2]]
        self._region = weak[0]
        occupied = [self._to_local(xy) for xy in self._used_check_points]
        occupied.extend(self._to_local(point.xy) for point in self.training)
        candidates = [xy for pair in zip(*(_near(self._to_local(xy)) for xy in weak)) for xy in pair]
        targets = _separate(candidates, occupied, 3)
        if not targets:
            self.failure_reason = "insufficient_checks"
            self._finish(False, "Для этой области закончились новые точки проверки.")
            return
        self._refinements += 1
        self.role = "train"
        self.message = "Добавим несколько точек там, где взгляд сбился"
        self._phase_points = []
        self._phase_targets = deque(map(self._to_screen, targets))
        self._phase_goal = len(targets)
        self._next_target()

    def _finish(self, passed, message):
        recoverable = self.failure_reason in {"no_frames", "low_fps", "face_gaps", "blink_gaps", "unstable_fixation"}
        if not passed and self._target is not None and recoverable:
            self._pending_retry = self.role, (self._target, *self._phase_targets)
        if self.game:
            self.report["game"] = self.game
        if not passed and self.failure_reason:
            self.report["failure_reason"] = self.failure_reason
        self.report["capture"] = self.diagnostics
        self.report["scope"] = "keyboard" if self.mode == "keyboard" else "screen"
        if self.keyboard_bounds is not None:
            self.report["keyboard_bounds"] = self.keyboard_bounds
            self.report["keyboard_key_size"] = self.keyboard_key_size
        keys = ("count", "mean_px", "median_px", "p90_px", "p95_px", "hit_rate", "jitter_px")
        if self.mode == "keyboard":
            keys += ("mean_box_radii", "p95_box_radii", "jitter_box_radii")
        self.report["checks"] = [
            {key: block[key] for key in keys} for block in self.round_reports
        ]
        self.report["seconds"] = self.elapsed_seconds
        self.status = "passed" if passed else "failed"
        self.role = "complete"
        self._target = None
        self.progress = float(passed)
        self.message = message
        self._window.clear()

    def to_profile(self, camera_key, screen_name="") -> Profile:
        if self.status != "passed" or self.model is None:
            raise ValueError("Calibration did not pass verification")
        previous = self.baseline
        if previous is not None:
            same_capture = (
                previous.camera_key == camera_key
                and previous.screen_size == self.screen_size
                and previous.screen_name == screen_name
            )
            previous = replace(previous, previous=None) if same_capture else None
        return Profile(
            camera_key, self.screen_size, self.model, tuple(self._fit_points()),
            tuple(self.verification), screen_name, previous,
            self.keyboard_bounds, self.keyboard_key_size,
            {key: self.report[key] for key in (
                "seconds", "rounds", "count", "mean_px", "median_px", "p90_px", "p95_px",
                "rmse_px", "hit_rate", "jitter_px", "repeat_center_error_px",
            ) if key in self.report},
        )
