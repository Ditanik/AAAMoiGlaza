"""Screen-coordinate estimators, held-out metrics and local calibration profiles."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np


ALGORITHMS = ("linear", "ridge", "rbf", "idw", "pose")
FEATURE_SCHEMA = "binocular-iris-face-pose-1"
_SCALE_FLOOR = np.array([.024, .007, .026, .012, .13, .13, .13, .05, .05, .045])
_DISTANCE_WEIGHTS = np.array([1., 1., .42, .42, .48, .48, .25, .35, .35, .42])
_PROFILE_VERSION = 2


def _array(values, *, ndim: int) -> np.ndarray:
    array = np.array(values, dtype=float, copy=True)
    if array.ndim != ndim or not array.size or not np.isfinite(array).all():
        raise ValueError("Invalid feature array")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class Point:
    xy: tuple[float, float]
    frames: np.ndarray
    identifier: str = ""
    session: str = ""
    pose: str = ""
    scatter: np.ndarray | None = None

    def __post_init__(self):
        x, y = map(float, self.xy)
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Target outside screen")
        object.__setattr__(self, "xy", (x, y))
        frames = _array(np.atleast_2d(self.frames), ndim=2)
        if frames.shape[1] < 2:
            raise ValueError("At least two input features are required")
        object.__setattr__(self, "frames", frames)
        if self.scatter is not None:
            scatter = _array(self.scatter, ndim=2)
            if (scatter.shape != (frames.shape[1],) * 2 or not np.allclose(scatter, scatter.T)
                    or np.max(np.abs(scatter)) > 100 or np.linalg.eigvalsh(scatter).min() < -1e-8):
                raise ValueError("Invalid fixation scatter")
            object.__setattr__(self, "scatter", scatter)

    def variation(self):
        if self.scatter is not None:
            return self.scatter
        residual = self.frames - self.median
        return residual.T @ residual / len(residual)

    @property
    def median(self) -> np.ndarray:
        return np.median(self.frames, axis=0)


@dataclass(frozen=True)
class Prediction:
    xy: tuple[float, float]
    confidence: float


def _coordinates(features, vertical_mix: float = .5) -> np.ndarray:
    """Pool the conjugate eye signal and retain binocular disagreement separately."""
    data = np.asarray(features, dtype=float)
    if data.shape[-1] != len(_SCALE_FLOOR):
        return data
    eye_a, eye_b = data[..., :2], data[..., 2:4]
    pooled = (eye_a + eye_b) / 2
    pooled[..., 1] = vertical_mix * eye_a[..., 1] + (1. - vertical_mix) * eye_b[..., 1]
    return np.concatenate((pooled, eye_a - eye_b, data[..., 4:]), axis=-1)


def _weights(width: int) -> np.ndarray:
    return _DISTANCE_WEIGHTS if width == len(_DISTANCE_WEIGHTS) else np.ones(width)


def _distances(rows: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    delta = (rows[:, None] - anchors[None, :]) * _weights(rows.shape[1])
    return np.mean(delta * delta, axis=-1)


def _basis(z: np.ndarray, algorithm: str, anchors: np.ndarray) -> np.ndarray:
    x, y = z[:, :2].T
    columns = [np.ones(len(z)), x, y]
    if algorithm == "linear":
        return np.column_stack(columns)
    if algorithm == "pose":
        # Affine binocular + explicit pose/translation/scale. Unlike the
        # polynomial estimator, this has no high-order extrapolation.
        return np.column_stack((np.ones(len(z)), z))
    # The ocular response saturates toward the edge. Higher-order terms apply
    # to the pooled gaze axes only, with linear pose and scale compensation.
    columns.extend((x * x, x * y, y * y, x**3, x*x*y, x*y*y, y**3))
    columns.extend(z[:, 2:].T)
    if algorithm == "rbf":
        columns.extend(np.exp(-1.6 * _distances(z, anchors)).T)
    return np.column_stack(columns)


def _regress(basis: np.ndarray, targets: np.ndarray, algorithm: str, n_anchors: int):
    gram = basis.T @ basis
    cross = basis.T @ targets
    penalty = np.full(basis.shape[1], .45)
    penalty[:3] = (0., .035, .035)
    nonlinear = np.zeros(len(penalty), dtype=bool)
    nonlinear[3:10] = True
    if algorithm == "rbf":
        nonlinear[-n_anchors:] = True
    options = []
    strengths = (1.,) if algorithm == "linear" else (.25, 1., 4., 16., 64.)
    for strength in strengths:
        trial_penalty = penalty.copy()
        trial_penalty[nonlinear] *= strength
        system = gram + np.diag(trial_penalty)
        solved = np.linalg.solve(system, np.column_stack((cross, basis.T)))
        estimate, projection = solved[:, :2], solved[:, 2:]
        # Analytic leave-one-fixation-out residual on the training set.
        # Independent check fixations never enter this choice of regularization.
        leverage = np.einsum("ij,ji->i", basis, projection)
        residual = (basis @ estimate - targets) / np.maximum(1e-6, 1. - leverage[:, None])
        options.append((np.mean(np.sum(residual**2, axis=1)), estimate))
    return min(options, key=lambda option: option[0])


@dataclass(frozen=True)
class GazeModel:
    algorithm: str
    center: np.ndarray
    scale: np.ndarray
    anchors: np.ndarray
    targets: np.ndarray
    coefficients: np.ndarray
    bias: tuple[float, float] = (0., 0.)
    repairs: tuple[tuple[float, float, float, float, float], ...] = ()
    vertical_mix: float = .5

    def predict_many(self, features, *, clipped: bool = True) -> np.ndarray:
        rows = np.atleast_2d(_coordinates(features, self.vertical_mix))
        z = np.clip((rows - self.center) / self.scale, -5., 5.)
        if self.algorithm == "idw":
            weights = 1. / np.maximum(_distances(z, self.anchors), 1e-4)**2
            mapped = (weights @ self.targets) / weights.sum(axis=1, keepdims=True)
        else:
            mapped = _basis(z, self.algorithm, self.anchors) @ self.coefficients
        mapped = mapped + self.bias
        for x, y, dx, dy, radius in self.repairs:
            distance = np.linalg.norm(mapped - (x, y), axis=1)
            weight = np.clip(1. - distance / radius, 0., 1.)
            mapped += (weight * weight * (3. - 2. * weight))[:, None] * (dx, dy)
        return np.clip(mapped, 0., 1.) if clipped else mapped

    def predict(self, features, quality: float = 1.) -> Prediction | None:
        if features is None:
            return None
        try:
            row = np.asarray(features, dtype=float)
            quality = float(quality)
        except (TypeError, ValueError, OverflowError):
            return None
        if (row.shape != self.center.shape or not np.isfinite(row).all()
                or np.any(np.abs(row) > 100) or not np.isfinite(quality)):
            return None
        mapped = self.predict_many(row, clipped=False)[0]
        z = (_coordinates(row, self.vertical_mix) - self.center) / self.scale
        delta = np.sqrt(_distances(z[None, :], self.anchors).min())
        low = self.anchors.min(axis=0)
        high = self.anchors.max(axis=0)
        excess = np.maximum(0., np.maximum(low - z, z - high))
        outside = float((excess * _weights(len(z))).max())
        extrapolation = float(np.maximum(0., np.maximum(-mapped, mapped - 1.)).max())
        penalty = max(0., delta - .55) + max(0., outside - .70) + 2. * extrapolation
        confidence = float(np.clip(quality, 0., 1.) * np.exp(-.9 * penalty))
        return Prediction(tuple(np.clip(mapped, 0., 1.)), confidence)

    def shifted(self, xy) -> GazeModel:
        return replace(self, bias=tuple(np.asarray(self.bias) + xy))

    def repaired(self, center, offset) -> GazeModel:
        effect = (*center, *offset, .26)
        return replace(self, repairs=(*self.repairs, effect))


def fit(points, algorithm: str = "ridge") -> GazeModel:
    points = tuple(points)
    if algorithm not in ALGORITHMS:
        raise ValueError("Unknown algorithm")
    if len(points) < 6 or len({point.xy for point in points}) < 6:
        raise ValueError("At least six distinct calibration targets are required")
    data = _array([point.median for point in points], ndim=2)
    targets = _array([point.xy for point in points], ndim=2)
    choices = (.5, .15, .85) if data.shape[1] == len(_SCALE_FLOOR) and algorithm != "idw" else (.5,)
    options = [
        _fit_coordinates(points, data, targets, algorithm, mix) for mix in choices
    ]
    return min(options, key=lambda option: option[0])[1]


def _fit_coordinates(points, data, targets, algorithm, mix):
    data = _coordinates(data, mix)
    center = data.mean(axis=0)
    floor = _SCALE_FLOOR if data.shape[1] == len(_SCALE_FLOOR) else .01
    scale = np.maximum(data.std(axis=0), floor)
    z = (data - center) / scale
    if algorithm == "idw":
        coefficients = np.zeros((1, 2))
        score = 0.
    elif algorithm == "pose":
        basis = _basis(z, algorithm, z)
        # Each fixation is one label. Penalize variation of the output
        # within a fixation, not the number of frames observed at a target.
        scatter = np.zeros((basis.shape[1], basis.shape[1]))
        transform = _coordinates(np.eye(len(scale)), mix) / scale
        for point in points:
            scatter[1:, 1:] += transform.T @ point.variation() @ transform
        penalty = np.full(basis.shape[1], .16)
        penalty[:3] = (0., .035, .035)
        penalty[3:5] = .8  # shrink inter-eye disagreement more strongly
        gram = basis.T @ basis + np.diag(penalty) + scatter
        projection = np.linalg.solve(gram, basis.T)
        coefficients = projection @ targets
        leverage = np.einsum("ij,ji->i", basis, projection)
        residual = (basis @ coefficients - targets) / np.maximum(1e-6, 1. - leverage[:, None])
        score = np.mean(np.sum(residual**2, axis=1))
    else:
        basis = _basis(z, algorithm, z)
        # One row per fixation gives each observed target equal weight
        # regardless of frame rate or dwell time.
        score, coefficients = _regress(basis, targets, algorithm, len(z))
    model = GazeModel(algorithm, center, scale, z, targets, coefficients, vertical_mix=mix)
    if algorithm == "pose":
        # Identical criterion from raw frames or persisted second moments.
        jitter = [float(np.trace(coefficients.T @ scatter @ coefficients)) / len(points)]
    else:
        jitter = [
            np.mean(np.sum((rows - np.median(rows, axis=0))**2, axis=1))
            for point in points if len(point.frames) > 1
            for rows in (model.predict_many(point.frames, clipped=False),)
        ]
    # Prefer binocular mixing unless an alternative improves the stability
    # and label prediction of the same training fixations.
    adjusted = score * (1.03 if mix != .5 else 1.) + .65 * np.mean(jitter or [0.])
    return adjusted, model


def evaluate(model: GazeModel, points, screen_size=(1920, 1080), *, hit_box=(.045, .055)) -> dict:
    """Evaluate target medians and within-fixation jitter, weighting fixations equally.

    hit_box is the normalized per-axis half extent around each test target.
    Box-radius error is 1 at the nearest edge along the largest error axis.
    """
    points = tuple(points)
    if not points:
        raise ValueError("No control fixations")
    radii = np.asarray(hit_box, dtype=float)
    if radii.shape != (2,) or not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("Invalid hit box")
    size = np.asarray(screen_size, dtype=float)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Invalid screen geometry")
    unbounded = [model.predict_many(point.frames, clipped=False) for point in points]
    predicted = [np.clip(rows, 0., 1.) for rows in unbounded]
    raw_delta = np.array([np.median(rows, axis=0) - point.xy for rows, point in zip(unbounded, points)])
    median = np.array([np.median(rows, axis=0) for rows in predicted])
    delta = median - np.array([point.xy for point in points])
    errors = np.linalg.norm(delta * size, axis=1)
    jitter = [
        np.sqrt(np.mean(np.sum(((rows - xy) * size)**2, axis=1)))
        for rows, xy in zip(predicted, median)
    ]
    normalized_jitter = [
        np.sqrt(np.mean(np.sum((rows - xy)**2, axis=1)))
        for rows, xy in zip(predicted, median)
    ]
    box_error = np.max(np.abs(delta / radii), axis=1)
    box_jitter = [
        np.sqrt(np.mean(np.max(np.abs((rows - xy) / radii), axis=1)**2))
        for rows, xy in zip(predicted, median)
    ]
    return {
        "count": len(points),
        "mean_px": float(errors.mean()),
        "unclipped_mean_px": float(np.linalg.norm(raw_delta * size, axis=1).mean()),
        "offscreen_frame_count": sum(int(np.any((rows < 0) | (rows > 1), axis=1).sum()) for rows in unbounded),
        "rmse_px": float(np.sqrt(np.mean(errors**2))),
        "diagonal_fraction": float(errors.mean() / np.linalg.norm(size)),
        "targets_xy": [list(point.xy) for point in points],
        "predicted_xy": median.tolist(),
        "median_px": float(np.median(errors)),
        "p90_px": float(np.percentile(errors, 90)),
        "p95_px": float(np.percentile(errors, 95)),
        "hit_rate": float(np.mean(box_error <= 1.)),
        "mean_box_radii": float(box_error.mean()),
        "p95_box_radii": float(np.percentile(box_error, 95)),
        "jitter_box_radii": float(np.mean(box_jitter)),
        "jitter_px": float(np.mean(jitter)),
        "jitter_normalized": float(np.mean(normalized_jitter)),
        "errors_px": errors.tolist(),
        "mean_normalized": float(np.linalg.norm(delta, axis=1).mean()),
        "p95_normalized": float(np.percentile(np.linalg.norm(delta, axis=1), 95)),
    }


@dataclass(frozen=True)
class Profile:
    camera_key: str
    screen_size: tuple[int, int]
    model: GazeModel
    training: tuple[Point, ...]
    verification: tuple[Point, ...]
    screen_name: str = ""
    previous: Profile | None = None
    keyboard_bounds: tuple[float, float, float, float] | None = None
    keyboard_key_size: tuple[float, float] | None = None
    validation: dict | None = None

    @property
    def rollback(self) -> GazeModel | None:
        return self.previous.model if self.previous is not None else None

    def reverted(self) -> Profile | None:
        return self.previous


def keyboard_geometry(bounds, key_size=None):
    """Validate screen-normalized keyboard geometry shared by fit and storage."""
    bounds = _array(bounds, ndim=1)
    if bounds.shape != (4,):
        raise ValueError("Не удалось определить область клавиатуры.")
    origin, extent = bounds[:2], bounds[2:]
    if np.any(origin < 0) or np.any(extent <= 0) or np.any(origin + extent > 1. + 1e-8):
        raise ValueError("Клавиатура должна целиком помещаться на экране.")
    keys = extent / (12., 4.) if key_size is None else _array(key_size, ndim=1)
    if keys.shape != (2,) or np.any(keys <= 0) or np.any(keys > extent):
        raise ValueError("Не удалось определить размер клавиш.")
    return tuple(bounds), tuple(keys)


def _model_dict(model: GazeModel) -> dict:
    return {
        "algorithm": model.algorithm,
        "center": model.center.tolist(),
        "scale": model.scale.tolist(),
        "anchors": model.anchors.tolist(),
        "targets": model.targets.tolist(),
        "coefficients": model.coefficients.tolist(),
        "bias": model.bias,
        "repairs": model.repairs,
        "vertical_mix": model.vertical_mix,
    }


def _read_model(raw: dict) -> GazeModel:
    algorithm = raw["algorithm"]
    center = _array(raw["center"], ndim=1)
    scale = _array(raw["scale"], ndim=1)
    anchors = _array(raw["anchors"], ndim=2)
    targets = _array(raw["targets"], ndim=2)
    coefficients = _array(raw["coefficients"], ndim=2)
    bias = _array(raw["bias"], ndim=1)
    repairs = raw.get("repairs", [])
    mix = float(raw.get("vertical_mix", .5))
    if algorithm not in ALGORITHMS or scale.shape != center.shape or np.any(scale <= 0) or not 0 <= mix <= 1:
        raise ValueError("Invalid model")
    if len(center) != len(_SCALE_FLOOR) or anchors.shape[1] != len(center):
        raise ValueError("Incompatible feature schema")
    if (targets.shape != (len(anchors), 2) or bias.shape != (2,) or not 6 <= len(anchors) <= 90
            or np.any(targets < 0) or np.any(targets > 1) or np.any(scale < 1e-6)
            or any(np.abs(a).max() > 1e5 for a in (anchors, center, scale, coefficients, bias))):
        raise ValueError("Invalid model dimensions")
    columns = 1 if algorithm == "idw" else _basis(anchors[:1], algorithm, anchors).shape[1]
    if coefficients.shape != (columns, 2):
        raise ValueError("Invalid model coefficients")
    if repairs:
        local = _array(repairs, ndim=2)
        if local.shape[1] != 5 or len(local) > 6 or np.any(local[:, 4] <= 0):
            raise ValueError("Invalid local correction")
        repairs = tuple(map(tuple, local))
    return GazeModel(algorithm, center, scale, anchors, targets, coefficients, tuple(bias), tuple(repairs), mix)


def _point_dict(point: Point) -> dict:
    # Median and a second moment suffice for pose fitting. No video,
    # ordered feature trace or per-frame timestamps are persisted.
    return {
        "xy": point.xy,
        "frames": [point.median.tolist()],
        "scatter": point.variation().tolist(),
        "identifier": point.identifier,
        "session": point.session,
        "pose": point.pose,
    }


def _profile_dict(profile: Profile) -> dict:
    return {
        "camera_key": profile.camera_key,
        "screen_size": profile.screen_size,
        "screen_name": profile.screen_name,
        "keyboard_bounds": profile.keyboard_bounds,
        "keyboard_key_size": profile.keyboard_key_size,
        "validation": profile.validation,
        "model": _model_dict(profile.model),
        "training": [_point_dict(point) for point in profile.training],
        "verification": [_point_dict(point) for point in profile.verification],
    }


def _read_profile(raw: dict, previous: Profile | None = None) -> Profile:
    model = _read_model(raw["model"])
    training = tuple(Point(**point) for point in raw["training"])
    verification = tuple(Point(**point) for point in raw["verification"])
    if len(training) < 6 or not verification:
        raise ValueError("Invalid profile")
    if any(point.frames.shape[1] != len(model.center) for point in training + verification):
        raise ValueError("Invalid profile features")
    bounds = raw.get("keyboard_bounds")
    keys = raw.get("keyboard_key_size")
    if bounds is not None:
        bounds, keys = keyboard_geometry(bounds, keys)
    elif keys is not None:
        raise ValueError("Invalid keyboard profile")
    validation = raw.get("validation")
    if validation is not None and (not isinstance(validation, dict) or any(
            type(value) not in (int, float) or not np.isfinite(value) or value < 0
            for value in validation.values())):
        raise ValueError("Invalid validation summary")
    if len({point.xy for point in training}) < 6 or len(training) > 90:
        raise ValueError("Invalid number of anchors")
    return Profile(
        raw["camera_key"], tuple(raw["screen_size"]), model, training, verification,
        raw["screen_name"], previous, bounds, keys, validation,
    )


class ProfileStore:
    """Persist independent per-camera, per-screen profiles with one rollback."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def path(self, camera_key, screen_size, screen_name="") -> Path:
        identity = json.dumps([camera_key, list(screen_size), screen_name], ensure_ascii=False)
        suffix = sha256(identity.encode("utf-8")).hexdigest()[:20]
        return self.directory / f"gaze-{suffix}.json"

    def load(self, camera_key, screen_size, screen_name="") -> Profile | None:
        path = self.path(camera_key, screen_size, screen_name)
        try:
            with path.open(encoding="utf-8") as file:
                raw = json.load(file)
            if raw["version"] != _PROFILE_VERSION or raw["schema"] != FEATURE_SCHEMA:
                return None
            previous = _read_profile(raw["previous"]) if raw["previous"] else None
            profile = _read_profile(raw["current"], previous)
            expected = (camera_key, tuple(screen_size), screen_name)
            for entry in (profile, previous):
                if entry and (entry.camera_key, entry.screen_size, entry.screen_name) != expected:
                    return None
            return profile
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, np.linalg.LinAlgError, RecursionError):
            return None

    def save(self, profile: Profile) -> None:
        path = self.path(profile.camera_key, profile.screen_size, profile.screen_name)
        payload = {
            "version": _PROFILE_VERSION,
            "schema": FEATURE_SCHEMA,
            "current": _profile_dict(profile),
            "previous": _profile_dict(profile.previous) if profile.previous is not None else None,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False,
            ) as file:
                temporary = Path(file.name)
                json.dump(payload, file, ensure_ascii=False, allow_nan=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
