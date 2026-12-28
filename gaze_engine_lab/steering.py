"""Virtual cursor driven by gaze displacement from an explicitly calibrated center."""

import math
from dataclasses import dataclass

import numpy as np


_FRESH_FOR = 0.19
_CONFIRM_FOR = 0.045
_SMOOTH_TAU = 0.10
_MAX_SPEED = 1.10  # Short screen edges per second, in physical pixels.


def _pair(value, name):
    pair = np.asarray(value, dtype=float)
    if pair.shape != (2,) or not np.isfinite(pair).all():
        raise ValueError(f"{name} must be a finite XY pair")
    return tuple(map(float, pair))


@dataclass
class _Axis:
    enter: float
    release: float
    jump: float
    full: float
    offset: float = 0.0
    pending: tuple[float, float] | None = None

    def reset(self):
        self.offset = 0.0
        self.pending = None

    def update(self, t, offset, dt):
        if abs(offset) <= self.release:
            # Use the raw sample here; a smoothed return to center would coast.
            self.reset()
        elif self.offset and abs(offset - self.offset) <= self.jump:
            alpha = -math.expm1(-dt / _SMOOTH_TAU)
            self.offset += alpha * (offset - self.offset)
        else:
            # A large change pauses this axis until it repeats coherently.
            # Do not keep integrating the old direction while it is in doubt.
            self.offset = 0.0
            if abs(offset) < self.enter:
                self.pending = None
            elif self.pending is None or abs(offset - self.pending[1]) > self.jump:
                self.pending = t, offset
            elif t - self.pending[0] >= _CONFIRM_FOR:
                self.offset = offset
                self.pending = None

        # Low gain just outside center; near-full deflection traverses the screen.
        amount = max(0.0, abs(self.offset) - self.release)
        throttle = min(1.0, amount / (self.full - self.release))
        return math.copysign(throttle ** 1.7, self.offset)


class Steering:
    """Keep a normalized virtual position; origin is the raw estimate at center.

    Supply new estimates (or None) to update(), and call tick() between frames.
    Both use the same monotonic clock. Estimates are used without screen clipping.
    An estimate newer than the last frame may arrive behind a display tick: it
    can steer from the current position if still fresh, but cannot move it back
    in time. Returned arrays are snapshots.
    """

    def __init__(self, screen, origin, start=(0.5, 0.5)):
        width, height = _pair(screen, "screen")
        if min(width, height) <= 0:
            raise ValueError("screen dimensions must be positive")
        self._scale = _MAX_SPEED * (min(width, height) / np.array([width, height]))
        self._origin = _pair(origin, "origin")
        self._position = np.clip(_pair(start, "start"), 0.0, 1.0)
        self._velocity = np.zeros(2)
        self._axes = (
            _Axis(enter=0.075, release=0.055, jump=0.055, full=0.34),
            _Axis(enter=0.120, release=0.085, jump=0.075, full=0.39),
        )
        self._time = self._last_frame = self._last_valid = None
        self.state = "Ожидание"

    @property
    def position(self) -> np.ndarray:
        return self._position.copy()

    @property
    def velocity(self) -> np.ndarray:
        return self._velocity.copy()

    def recenter(self, origin):
        """Replace the calibrated center and freeze without resetting position."""
        self._origin = _pair(origin, "origin")
        self._last_frame = self._time
        self._stop("Ожидание")

    def _stop(self, state):
        self._velocity.fill(0.0)
        self._last_valid = None
        for axis in self._axes:
            axis.reset()
        self.state = state

    def _limit_velocity(self):
        outward = ((self._position <= 0) & (self._velocity < 0)) | (
            (self._position >= 1) & (self._velocity > 0)
        )
        self._velocity[outward] = 0.0
        if self.state == "Движение" and not self._velocity.any():
            self.state = "Край"

    def _advance(self, t):
        if self._time is not None and t <= self._time:
            return
        if self._last_valid is not None:
            deadline = self._last_valid + _FRESH_FOR
            # A late tick integrates only the portion with a fresh estimate.
            dt = min(t, deadline) - self._time
            np.clip(
                self._position + self._velocity * dt, 0.0, 1.0, out=self._position
            )
            self._limit_velocity()
            if t >= deadline:
                self._stop("Нет взгляда")
        self._time = t

    def tick(self, t) -> np.ndarray:
        """Integrate the current velocity only while the estimate is fresh."""
        if math.isfinite(t):
            self._advance(t)
        return self.position

    def update(self, t, raw_xy_or_None) -> np.ndarray:
        """Integrate up to t, then process a fresh estimate or stop on loss."""
        if not math.isfinite(t) or (
            self._last_frame is not None and t <= self._last_frame
        ):
            return self.position

        self._last_frame = t
        self._advance(t)
        if raw_xy_or_None is None or self._time >= t + _FRESH_FOR:
            self._stop("Нет взгляда")
            return self.position

        try:
            x, y = _pair(raw_xy_or_None, "gaze")
            offsets = x - self._origin[0], y - self._origin[1]
            if not all(map(math.isfinite, offsets)):
                raise ValueError("gaze displacement is not finite")
        except (TypeError, ValueError, OverflowError):
            self._stop("Нет взгляда")
            return self.position

        dt = 0.0 if self._last_valid is None else t - self._last_valid
        self._last_valid = t
        throttle = [axis.update(t, offset, dt) for axis, offset in zip(self._axes, offsets)]
        magnitude = math.hypot(*throttle)
        self._velocity[:] = self._scale * np.array(throttle) / max(1.0, magnitude)
        if magnitude:
            self.state = "Движение"
            self._limit_velocity()
        elif any(axis.pending is not None for axis in self._axes):
            self.state = "Проверка"
        else:
            self.state = "Центр"
        return self.position
