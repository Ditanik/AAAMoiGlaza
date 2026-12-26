"""Adaptive fixation collection with fresh checks after each model change."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import time
from uuid import uuid4

import numpy as np

from .models import GazeModel, Point, Profile, evaluate, fit


_GRID = (
    (.50, .50), (.10, .12), (.90, .86), (.90, .12), (.10, .86),
    (.50, .12), (.10, .50), (.90, .50), (.50, .86),
)
_POSE_GUIDES = {
    (.44, .54): ("left", "Если удобно, слегка поверни голову влево и смотри на точку"),
    (.56, .54): ("right", "Если удобно, слегка поверни голову вправо и смотри на точку"),
    (.50, .64): ("farther", "Если удобно, сядь чуть дальше и смотри на точку"),
}
_FIXATION_CUE = "Смотри на точку, пока круг не заполнится"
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
_MAX_POINT_RETRIES = 2
_MIN_QUALITY = .56
_MAX_REFINEMENTS = 2
_MIN_SEPARATION = .047
_STABILITY = np.array([.026, .012, .026, .012, .064, .062, .067, .019, .019, .018])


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


class Calibration:
    """Run training and held-out verification one visible target at a time."""

    def __init__(
        self, screen_size, algorithm="ridge", baseline=None, targets=None,
        *, _mode="full", _confirmed=(), _region=None,
    ):
        self.screen_size = tuple(screen_size)
        self.algorithm = algorithm
        self.baseline: Profile | None = baseline
        self.mode = _mode
        self.session = uuid4().hex
        self.training: list[Point] = []
        self.verification: list[Point] = []
        self.model: GazeModel | None = None
        self.report: dict = {}
        self.round_reports: list[dict] = []
        self.failure_reason = ""
        self.status = "collecting"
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
        self._attempt = 0
        self._refinements = 0
        self._used_check_points: list[tuple[float, float]] = []
        self._next_target()
        if _mode == "personalize" and _confirmed:
            self.training.extend(_confirmed)
            self._candidate_ready()

    @classmethod
    def repair(cls, screen_size, baseline, xy):
        if len(baseline.model.repairs) >= 6:
            raise ValueError("Накопилось несколько уточнений. Пройди полную калибровку.")
        used = [point.xy for point in (*baseline.training, *baseline.verification)]
        targets = _separate(_near(xy), used, 3)
        if len(targets) < 2:
            raise ValueError("В этой области уже много меток. Лучше пройти полную калибровку.")
        return cls(screen_size, baseline.model.algorithm, baseline, targets, _mode="repair", _region=xy)

    @classmethod
    def drift(cls, screen_size, baseline):
        # This center sample is explicitly labelled by the user. Startup
        # never applies a correction to an inferred, unconfirmed fixation.
        return cls(screen_size, baseline.model.algorithm, baseline, ((.50, .50),), _mode="drift")

    @classmethod
    def personalize(cls, screen_size, baseline, points=None):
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

    def _next_target(self):
        self.target = self._phase_targets.popleft() if self._phase_targets else None
        self._target_since = self._last_timestamp
        self._window.clear()
        self._attempt = 0
        self.progress = 0.
        if self.target is not None:
            self.message = self._target_cue()[1]

    def _target_cue(self):
        if self.role == "train":
            return self._pose_guides.get(self.target, ("", _FIXATION_CUE))
        return "", "Сядь как обычно и смотри на точку до заполнения круга"

    def tick(self, timestamp=None):
        """Advance wall-clock time even when the camera delivers no frames."""
        now = time.monotonic() if timestamp is None else timestamp
        if self.status != "collecting":
            return
        if self.started_at is None:
            self.started_at = now
        self.elapsed_seconds = max(self.elapsed_seconds, now - self.started_at)
        if self._target_since is None:
            self._target_since = now
        if now - self._target_since < _FIXATION_TIMEOUT:
            return
        if self._attempt >= _MAX_POINT_RETRIES:
            self.failure_reason = "fixation_timeout"
            self._finish(False, "Не удалось удержать точку. Проверь камеру и освещение, затем попробуй ещё раз.")
            return
        self._attempt += 1
        self._target_since = now
        self._window.clear()
        self.progress = 0.
        self.message = "Ещё немного. Смотри на точку и держи голову спокойно."

    def consume(self, features, quality, timestamp, blink=False):
        if self.status != "collecting" or self.target is None:
            return
        if self._last_timestamp is not None and timestamp <= self._last_timestamp:
            return
        self._last_timestamp = timestamp
        self.tick(timestamp)
        grace = _POSE_GRACE if self._target_cue()[0] else _TIMING_GRACE
        if self.status != "collecting" or timestamp - self._target_since < grace:
            return
        if blink:
            self._window.clear()
            self.progress = 0.
            self.message = "Снова посмотри на точку"
            return
        if features is None or not np.isfinite(quality) or quality < _MIN_QUALITY:
            if self._last_frame is None or timestamp - self._last_frame > .30:
                self._window.clear()
                self.progress = 0.
                self.message = "Лицо должно быть хорошо видно."
            return
        features = np.asarray(features, dtype=float)
        if features.ndim != 1 or len(features) < 2 or not np.isfinite(features).all():
            return
        if self._last_frame is not None and timestamp - self._last_frame > .30:
            self._window.clear()
        self._last_frame = timestamp
        self._window.append((timestamp, features))
        while len(self._window) > _MIN_SAMPLES and timestamp - self._window[1][0] >= _STABLE_SECONDS:
            self._window.popleft()
        limits = _STABILITY if len(features) == len(_STABILITY) else .035
        rows = np.array([row for _, row in self._window])
        span = timestamp - self._window[0][0]
        self.progress = min(1., span / _STABLE_SECONDS)
        self.message = self._target_cue()[1]
        if span >= _STABLE_SECONDS and len(rows) >= _MIN_SAMPLES:
            median = np.median(rows, axis=0)
            clean = rows[np.all(np.abs(rows - median) <= limits, axis=1)]
            spread = np.ptp(np.percentile(clean, (15, 85), axis=0), axis=0) if len(clean) else np.inf
            if len(clean) >= max(_MIN_SAMPLES, .78 * len(rows)) and np.all(spread <= limits):
                self._capture(clean)
            else:
                # Keep the moving window after a brief detector jump. A
                # single noisy frame must not restart a slow camera's streak.
                self.progress = .5
                self.message = "Задержи взгляд на точке"

    def _capture(self, frames):
        point = Point(
            self.target, frames, str(self.completed + 1), self.session, self._target_cue()[0],
        )
        self._phase_points.append(point)
        self.completed += 1
        self._next_target()
        if self.target is not None:
            return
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
                    self._finish(False, "Смещение слишком велико. Пройди полную калибровку.")
                    return
                self.model = base.model.shifted(offset)
            elif self.mode == "repair":
                predicted = base.model.predict_many([point.median for point in self.training])
                offset = np.median(np.array([point.xy for point in self.training]) - predicted, axis=0)
                if np.any(np.abs(offset) > .14):
                    self._finish(False, "В этой области слишком большое смещение. Пройди полную калибровку.")
                    return
                center = np.clip(self._region - offset, 0., 1.)
                self.model = base.model.repaired(center, offset)
            else:
                self.model = fit(self._fit_points(), self.algorithm)
        except (ValueError, np.linalg.LinAlgError):
            self._finish(False, "Не хватило стабильных точек. Попробуй пройти калибровку ещё раз.")
            return
        self.role = "check"
        self.message = "Проверим, как взгляд попадает в новые точки"
        self._phase_targets = deque(self._check_targets())
        self._next_target()
        if self.target is None:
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
        remaining = list(_FIRST_CHECK + _CHECK_POOL)
        if self._region is not None:
            remaining = (
                _near(self._region)[2:] + list(_FIRST_CHECK) + list(_CHECK_POOL)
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
        return chosen + extras[:(3 if self.mode != "full" else 1)]

    def _review(self):
        self.verification = self._phase_points
        self._used_check_points.extend(point.xy for point in self.verification)
        if len(self.verification) < 4 or _covers(self.verification) < 3:
            self._finish(False, "Не хватило независимых точек для проверки.")
            return
        self.report = evaluate(self.model, self.verification, self.screen_size)
        self.round_reports.append(self.report)
        self.report["seconds"] = self.elapsed_seconds
        self.report["rounds"] = len(self.round_reports)
        acceptable = self._passes_fine_check(self.report)
        if self.mode != "full":
            self._review_update(acceptable)
            return
        if acceptable:
            self.role = "repeat"
            self._phase_points = []
            self._phase_targets = deque(((.50, .50),))
            self._next_target()
            return
        if self.report["jitter_normalized"] > .075:
            self.failure_reason = "unstable"
            self._finish(False, "Взгляд слишком скачет. Подвинься ближе, выровняй свет и попробуй снова.")
            return
        if self._refinements >= _MAX_REFINEMENTS:
            self.failure_reason = "spatial_accuracy"
            self._finish(False, "Точности пока не хватает. Попробуй сесть ближе и пройти калибровку заново.")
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

    def _review_repeat(self):
        repeat = evaluate(self.model, self._phase_points, self.screen_size)
        self.report["seconds"] = self.elapsed_seconds
        self.report["repeat_center_error_px"] = repeat["mean_px"]
        self.report["repeat_center_jitter_px"] = repeat["jitter_px"]
        stable = repeat["hit_rate"] == 1. and repeat["jitter_normalized"] <= .042
        if not stable:
            self.failure_reason = "repeat_center"
        self._finish(
            stable, "Калибровка готова" if stable else
            "В центре экрана точность не подтвердилась. Проверь положение камеры и пройди калибровку заново.",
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
        occupied = self._used_check_points + [point.xy for point in self.training]
        candidates = [xy for pair in zip(*map(_near, weak)) for xy in pair]
        targets = _separate(candidates, occupied, 3)
        if not targets:
            self._finish(False, "Для этой области лучше пройти полную калибровку заново.")
            return
        self._refinements += 1
        self.role = "train"
        self.message = "Добавим несколько точек там, где взгляд сбился"
        self._phase_points = []
        self._phase_targets = deque(targets)
        self._next_target()

    def _finish(self, passed, message):
        if not passed and self.failure_reason:
            self.report["failure_reason"] = self.failure_reason
        self.status = "passed" if passed else "failed"
        self.role = "complete"
        self.target = None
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
        )
