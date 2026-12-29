"""Incremental personal gaze regression from fixation medians (NumPy only)."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np


_VERSION = 1
_HIDDEN = 16
_REPLAY_LIMIT = 8 * 19
_LEARN_LOCK = Lock()


def _finite(values):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError("Expected real neural gaze data")
    array = array.astype(float, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("Expected finite neural gaze data")
    return array


@dataclass
class _Model:
    count: int
    mean: np.ndarray
    scale: np.ndarray
    weights: tuple
    centers: np.ndarray
    targets: np.ndarray

    def predict(self, x) -> np.ndarray:
        x = _finite(x)
        if x.shape != self.mean.shape:
            raise ValueError("Wrong neural gaze feature shape")
        w1, b1, w2, b2 = self.weights
        with np.errstate(over="raise", invalid="raise"):
            xy = np.tanh(((x - self.mean) / self.scale) @ w1 + b1) @ w2 + b2
        return np.clip(xy + 0.5, 0.0, 1.0)


def load(path: Path) -> _Model | None:
    """Load a saved model; only a missing file is treated as no model."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (type(data["version"]) is not int or data["version"] != _VERSION
                or type(data["count"]) is not int or data["count"] < 1):
            raise ValueError("Invalid version or series count")
        mean, scale, centers, targets = (
            _finite(data[key]) for key in ("mean", "scale", "centers", "targets")
        )
        weights = tuple(_finite(weight) for weight in data["weights"])
        width = mean.size
        if (width < 2 or mean.shape != (width,) or scale.shape != mean.shape
                or np.any(scale <= 0)
                or tuple(w.shape for w in weights) != ((width, _HIDDEN), (_HIDDEN,), (_HIDDEN, 2), (2,))
                or not 9 <= len(centers) <= _REPLAY_LIMIT
                or centers.shape != (len(centers), width)
                or targets.shape != (len(centers), 2)
                or np.any((targets < 0) | (targets > 1))):
            raise ValueError("Invalid model or replay arrays")
    except FileNotFoundError:
        return None
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid neural gaze model: {path}") from error
    return _Model(data["count"], mean, scale, weights, centers, targets)


def _fixations(groups, targets):
    targets = _finite(targets)
    if (targets.shape != (len(groups), 2) or np.any((targets < 0) | (targets > 1))
            or len(np.unique(targets, axis=0)) < 9
            or np.linalg.matrix_rank(targets - targets[0]) < 2):
        raise ValueError("Expected at least nine distinct calibration targets on two axes")
    centers = []
    width = None
    for group in groups:
        group = _finite(group)
        if (group.ndim != 2 or group.shape[0] < 7 or group.shape[1] < 2
                or (width is not None and group.shape[1] != width)):
            raise ValueError("Invalid neural gaze fixation")
        width = group.shape[1]
        centers.append(np.median(group, axis=0))
    centers = np.stack(centers)
    if np.linalg.matrix_rank(centers - centers[0]) < 2:
        raise ValueError("No two-axis signal in fixation medians")
    return centers, targets


def _train(x, y, weights):
    """Full-batch Adam for one tanh layer and a linear xy head."""
    w1, b1, w2, b2 = weights
    mean_grad = [np.zeros_like(w) for w in weights]
    mean_square = [np.zeros_like(w) for w in weights]
    for step in range(1, 201):
        hidden = np.tanh(x @ w1 + b1)
        error = (hidden @ w2 + b2 - y) / len(x)
        back = (error @ w2.T) * (1 - hidden**2)
        gradients = (
            x.T @ back + 0.001 * w1, back.sum(axis=0),
            hidden.T @ error + 0.001 * w2, error.sum(axis=0),
        )
        rate = 0.006 * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
        for weight, grad, avg, square in zip(weights, gradients, mean_grad, mean_square):
            avg *= 0.9
            avg += 0.1 * grad
            square *= 0.999
            square += 0.001 * grad**2
            weight -= rate * avg / (np.sqrt(square) + 1e-8)


def _save(path, model):
    data = dict(
        version=_VERSION, count=model.count, mean=model.mean.tolist(), scale=model.scale.tolist(),
        weights=[w.tolist() for w in model.weights],
        centers=model.centers.tolist(), targets=model.targets.tolist(),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, allow_nan=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def learn(path: Path, groups, targets) -> int:
    """Add one calibration series and return the cumulative count.

    Training reuses the saved weights and the latest fixation medians. Calls in
    this process are serialized; readers can load the last complete snapshot.
    """
    centers, targets = _fixations(groups, targets)
    with _LEARN_LOCK:
        previous = load(path)
        width = centers.shape[1]
        if previous is not None:
            if width != previous.mean.size:
                raise ValueError("Neural gaze feature layout changed")
            centers = np.concatenate((previous.centers, centers))
            targets = np.concatenate((previous.targets, targets))

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            mean = centers.mean(axis=0)
            sd = centers.std(axis=0)
            floor = max(0.1 * np.sqrt(np.mean(sd**2)), 1e-6)
            scale = np.maximum(sd, floor)
            if previous is None:
                rng = np.random.default_rng(42)
                weights = (rng.normal(0, 0.3 / np.sqrt(width), (width, _HIDDEN)),
                           np.zeros(_HIDDEN), np.zeros((_HIDDEN, 2)), np.zeros(2))
                count = 1
            else:
                # Preserve the old prediction when changing input normalization.
                w1, b1, w2, b2 = previous.weights
                weights = ((scale / previous.scale)[:, None] * w1,
                           b1 + ((mean - previous.mean) / previous.scale) @ w1,
                           w2, b2)
                count = previous.count + 1
            _train((centers - mean) / scale, targets - 0.5, weights)
        _save(path, _Model(count, mean, scale, weights, centers[-_REPLAY_LIMIT:], targets[-_REPLAY_LIMIT:]))
    return count
