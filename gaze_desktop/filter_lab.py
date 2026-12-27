"""Reproduce the desktop gaze smoothing experiment with python -m gaze_desktop.filter_lab."""

import argparse
from dataclasses import dataclass
import json
import math

import numpy as np

from aaaglaza.gaze.smoothing import EMASmoother, OneEuroSmoother


FPS = (7.5, 30)
FILTERS = ("raw", "ema", "one_euro", "kalman", "guarded_euro")
# Coordinates are in screen pixels. Every filter observes the same samples.
_TARGETS = ((430., 360.), (760., 260.), (615., 570.), (1010., 475.), (870., 395.))
_CHANGE_TIMES = (2.43, 4.77, 7.19, 9.63)
_END = 12.
_SETTLE_RADIUS = 40.
_SETTLE_HOLD = .14
_SETTLE_LIMIT = 1.2
_FIXATION_WARMUP = .8
_OVERSHOOT_WINDOW = .7
_LARGE_JUMP = 35.


class Raw:
    def update(self, x, y, dt):
        return x, y

    def reset(self):
        pass


class TimedEMA(EMASmoother):
    """EMA with a constant time scale at different frame rates."""

    def __init__(self, cutoff_hz=2.):
        super().__init__()
        self.cutoff_hz = cutoff_hz

    def update(self, x, y, dt):
        self.alpha = -math.expm1(-2 * math.pi * self.cutoff_hz * dt)
        return super().update(x, y)


class Kalman:
    """Two independent constant-velocity states sharing a 2-by-2 covariance."""

    def __init__(self, noise_px=8., acceleration_px_s2=900.):
        self.noise_px = noise_px
        self.acceleration_px_s2 = acceleration_px_s2
        self.reset()

    def reset(self):
        self.state = None
        self.covariance = np.diag([self.noise_px ** 2, 100. ** 2])

    def update(self, x, y, dt):
        observation = np.array([x, y])
        if self.state is None:
            self.state = np.vstack((observation, np.zeros(2)))
            return x, y
        transition = np.array([[1., dt], [0., 1.]])
        acceleration = np.array([dt ** 2 / 2, dt]) * self.acceleration_px_s2
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + np.outer(acceleration, acceleration)
        gain = self.covariance[:, 0] / (self.covariance[0, 0] + self.noise_px ** 2)
        self.state += np.outer(gain, observation - self.state[0])
        self.covariance -= np.outer(gain, self.covariance[0])
        return tuple(self.state[0])


class GuardedEuro:
    """Wait for a second nearby sample before forwarding a large displacement."""

    def __init__(self, jump_px=55., confirmation_px=35.):
        self.smoother = OneEuroSmoother()
        self.jump_px = jump_px
        self.confirmation_px = confirmation_px
        self.reset()

    def reset(self):
        self.smoother.reset()
        self.last = self.pending = self.output = None
        self.waited = 0.

    def update(self, x, y, dt):
        point = x, y
        if self.last is not None and math.dist(point, self.last) > self.jump_px:
            if self.pending is None or math.dist(point, self.pending) > self.confirmation_px:
                # Replace a disconnected candidate. Neither candidate enters the smoother.
                self.pending = point
                self.waited += dt
                return self.output
        self.pending = None
        self.output = self.smoother.update(x, y, dt + self.waited)
        self.waited = 0.
        self.last = point
        return self.output


def create_filter(name):
    """Return a filter with update(x, y, dt_seconds) and reset().

    Send finite pixel coordinates at increasing times. On a missing sample or
    tracking loss, reset instead of extrapolating or passing a synthetic point.
    """
    constructors = {
        "raw": Raw, "ema": TimedEMA, "one_euro": OneEuroSmoother,
        "kalman": Kalman, "guarded_euro": GuardedEuro,
    }
    return constructors[name]()


@dataclass(frozen=True)
class Sequence:
    time: np.ndarray
    phase: np.ndarray
    truth: np.ndarray
    observed: np.ndarray
    step_times: tuple


def sequence(fps, seed=121, *, impulses=True):
    """Build a 12 s trace with stationary biased measurements and four sharp steps."""
    rng = np.random.default_rng(seed)
    time = np.arange(0., _END, 1. / fps)
    phase = np.searchsorted(_CHANGE_TIMES, time, side="right")
    truth = np.asarray(_TARGETS)[phase]
    observed = truth + (12., -9.) + rng.normal(0., 8., truth.shape)
    if impulses:
        # Two separated impulses per plateau, at the same physical times across FPS.
        starts = np.asarray((0., *_CHANGE_TIMES))
        instants = (starts[:, None] + (.97, 1.71)).ravel()
        indices = np.searchsorted(time, instants)
        angles = rng.uniform(-math.pi, math.pi, len(indices))
        magnitude = rng.uniform(86., 145., len(indices))
        observed[indices] += magnitude[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    return Sequence(time, phase, truth, observed, _CHANGE_TIMES)


def filter_sequence(trace, name):
    smoother = create_filter(name)
    step = np.diff(trace.time, prepend=trace.time[0])
    return np.asarray([smoother.update(x, y, dt) for (x, y), dt in zip(trace.observed, step)])


def _measurements(trace, estimates):
    errors = np.linalg.norm(estimates - trace.truth, axis=1)
    measurements = {name: [] for name in (
        "fixation_error_sq", "jitter_sq", "fixation_jumps_px", "settling_ms", "overshoot_px",
    )}
    for phase, started in enumerate((0., *trace.step_times)):
        mask = trace.phase == phase
        time = trace.time[mask]
        estimated = estimates[mask]
        phase_errors = errors[mask]
        stable = time - started >= _FIXATION_WARMUP
        fixation = estimated[stable]
        if len(fixation):
            measurements["fixation_error_sq"].extend(phase_errors[stable] ** 2)
            measurements["jitter_sq"].extend(np.sum((fixation - fixation.mean(axis=0)) ** 2, axis=1))
            measurements["fixation_jumps_px"].extend(np.linalg.norm(np.diff(fixation, axis=0), axis=1))
        if phase == 0:
            continue
        transient = (time - started) <= _SETTLE_LIMIT
        times = time[transient]
        inside = phase_errors[transient] <= _SETTLE_RADIUS
        settling = next((
            (stamp - started) * 1000 for index, stamp in enumerate(times)
            if (end := np.searchsorted(times, stamp + _SETTLE_HOLD - 1e-9)) < len(times)
            and inside[index:end + 1].all()
        ), None)
        measurements["settling_ms"].append(settling)
        start_target, end_target = np.asarray(_TARGETS[phase - 1: phase + 1])
        direction = end_target - start_target
        direction /= np.linalg.norm(direction)
        overshoot = (estimated[(time - started) <= _OVERSHOOT_WINDOW] - end_target) @ direction
        if overshoot.size:
            measurements["overshoot_px"].append(max(0., float(overshoot.max())))
    return measurements


def compare(*, first_seed=121, repeats=20):
    """Return paired synthetic measurements for clean noise and intermittent impulses."""
    if repeats < 1:
        raise ValueError("At least one repeat is required")
    results = []
    for fps in FPS:
        for impulses in (False, True):
            traces = [sequence(fps, first_seed + trial, impulses=impulses) for trial in range(repeats)]
            for name in FILTERS:
                pooled = {}
                for trace in traces:
                    measurements = _measurements(trace, filter_sequence(trace, name))
                    for key, values in measurements.items():
                        pooled.setdefault(key, []).extend(values)
                settled = [value for value in pooled["settling_ms"] if value is not None]
                jumps = np.asarray(pooled["fixation_jumps_px"])
                results.append({
                    "fps": fps, "impulses": impulses, "filter": name,
                    "fixation_rmse_px": float(np.sqrt(np.mean(pooled["fixation_error_sq"]))),
                    "fixation_jitter_px": float(np.sqrt(np.mean(pooled["jitter_sq"]))),
                    "jump_p99_px": float(np.percentile(jumps, 99)),
                    "large_jump_rate": float(np.mean(jumps > _LARGE_JUMP)),
                    "settling_p50_ms": float(np.median(settled)) if settled else None,
                    "settling_p90_ms": float(np.percentile(settled, 90)) if settled else None,
                    "settled": len(settled), "steps": len(pooled["settling_ms"]),
                    "overshoot_p90_px": float(np.percentile(pooled["overshoot_px"], 90)),
                })
    return {"source": "synthetic", "first_seed": first_seed, "repeats": repeats, "results": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=121)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    print(json.dumps(compare(first_seed=args.seed, repeats=args.repeats), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
