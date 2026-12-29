"""Causal gaze smoothing for normalized XY samples at about 7.5–30 Hz."""

import math

import numpy as np


_FIXATION_TAU_S = 0.22
_JUMP_RADIUS = 0.05
_CONFIRM_RADIUS = 0.025
_CONFIRM_WINDOW_S = 0.20
_RESET_GAP_S = 0.35


class GazeFilter:
    """Smooth fixations, and switch to a new one after two coherent samples.

    The first valid sample seeds the filter. A large jump holds the previous
    result until the next sample confirms a nearby displacement. Small shifts
    follow the fixation smoother and therefore lag. A coherent burst of bad
    data can look like a real movement; this filter cannot correct bias or
    validate the first point after a tracking gap.
    """

    def __init__(self) -> None:
        self._last_t: float | None = None
        self._last_valid_t: float | None = None
        self._position: np.ndarray | None = None
        self._candidate: np.ndarray | None = None
        self._pending = []

    def update(self, t_seconds: float, xy: np.ndarray | None) -> np.ndarray | None:
        """Return an independent, unclipped XY result, or None for a lost sample.

        Time must be finite and strictly increasing; invalid times are ignored.
        Missing or invalid XY breaks jump confirmation but preserves the
        fixation through short gaps. A sample after a gap of at least 350 ms
        starts a new fixation, even if no missing frames were reported.
        """
        if not math.isfinite(t_seconds) or (
            self._last_t is not None and t_seconds <= self._last_t
        ):
            return None

        self._last_t = t_seconds
        if xy is None:
            self._candidate = None
            self._pending.clear()
            return None

        point = np.asarray(xy, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            self._candidate = None
            self._pending.clear()
            return None

        previous_t = self._last_valid_t
        self._last_valid_t = t_seconds
        if previous_t is None or t_seconds - previous_t >= _RESET_GAP_S:
            self._position = point.copy()
            self._candidate = None
            self._pending.clear()
            return self._position.copy()

        dt = t_seconds - previous_t
        position = self._position
        delta = point - position
        distance = math.hypot(*delta)
        candidate = self._candidate
        self._candidate = None

        if distance <= _JUMP_RADIUS:
            # A continuous-time EMA keeps the smoothing timescale across FPS.
            alpha = -math.expm1(-dt / _FIXATION_TAU_S)
            self._position = position + alpha * delta
        elif candidate is not None and dt <= _CONFIRM_WINDOW_S:
            candidate_distance = math.hypot(*(candidate - position))
            tolerance = max(_CONFIRM_RADIUS, 0.65 * min(distance, candidate_distance))
            if math.hypot(*(point - candidate)) <= tolerance:
                # Two noisy estimates a few percent apart are common even
                # when reading one spot. Ease small relocations; keep large
                # deliberate gaze changes responsive.
                if max(distance, candidate_distance) < .16:
                    midpoint = (candidate + point) / 2
                    alpha = -math.expm1(-2 * dt / _FIXATION_TAU_S)
                    self._position = position + alpha * (midpoint - position)
                else:
                    self._position = point.copy()
            else:
                self._candidate = point.copy()
        else:
            self._candidate = point.copy()

        if self._candidate is None:
            self._pending.clear()
        else:
            self._pending.append(point.copy())
            # At <5 FPS or with persistent noise a pair may never confirm.
            # Never keep returning a stale point indefinitely as a live measurement.
            if len(self._pending)>=3:
                median = np.median(self._pending,axis=0)
                self._position = (position + median) / 2 if math.hypot(*(median-position)) < .16 else median
                self._pending.clear()
                self._candidate = None

        return self._position.copy()
