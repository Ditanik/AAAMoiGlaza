"""Numerical port of gazetrack's grid and grid+aligned-pursuit calibration.

Copyright (c) 2026 Washington X. Quevedo (gazetrack).
Acknowledgment and MIT license: COMMUNITY.md.
"""

from itertools import combinations_with_replacement
import warnings

import numpy as np


FEATURE_NAMES = ("gaze_yaw", "gaze_pitch", "head_yaw", "head_pitch")
ALPHA_GRID = np.logspace(-1, 3, 13)


def _design(features, mean, scale, powers):
    standardized = (features - mean) / scale
    return np.column_stack([np.prod(standardized[:, term], axis=1) for term in powers])


def _prepared_split(train, targets, weights, validation, powers):
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1.0
    design = _design(train, mean, scale, powers)
    x_center = np.average(design, axis=0, weights=weights)
    y_center = np.average(targets, axis=0, weights=weights)
    sw = np.sqrt(weights[:, None])
    x = (design - x_center) * sw
    y = (targets - y_center) * sw
    val = _design(validation, mean, scale, powers) - x_center
    return x.T @ x, x.T @ y, val, y_center, mean, scale, x_center


def _coefficients(gram, cross, alpha):
    return np.linalg.solve(gram + alpha * np.eye(len(gram)), cross)


def _arrays(features, targets, weights):
    features = np.asarray(features, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != 4 or targets.shape != (len(features), 2):
        raise ValueError("Expected (N, 4) angular features and (N, 2) screen targets")
    weights = np.ones(len(features)) if weights is None else np.asarray(weights, dtype=np.float64)
    if (
        weights.shape != (len(features),)
        or np.any(weights <= 0)
        or not all(np.isfinite(x).all() for x in (features, targets, weights))
    ):
        raise ValueError("Calibration requires finite samples and positive finite weights")
    return features, targets, weights


class GazetrackCalibration:
    """Weighted polynomial Ridge, with CV selection and unclipped predictions."""

    def __init__(self):
        self.alpha = self.degree = self.cv_error_px = None
        self._model = None

    def fit(self, features, targets_px, sample_weight=None):
        """Fit grid calibration with one already-aggregated sample per target."""
        features, targets, weights = _arrays(features, targets_px, sample_weight)
        if len(features) < 3 or len(np.unique(targets, axis=0)) != len(targets):
            raise ValueError("Grid calibration requires at least three distinct targets")
        # Each target is its own CV fold; preprocess from the training rows.
        index = np.arange(len(features))
        splits = [(index[index != i], index[i : i + 1]) for i in index]
        return self._fit(features, targets, weights, splits, degrees=(2,))

    def fit_combined(
        self,
        features,
        targets_px,
        pursuit_features,
        pursuit_targets_px,
        sample_weight=None,
        pursuit_weight=None,
    ):
        """Fit grid and time-ordered pursuit samples after lag alignment."""
        grid, grid_targets, grid_weights = _arrays(features, targets_px, sample_weight)
        pursuit, pursuit_targets, pursuit_weights = _arrays(
            pursuit_features, pursuit_targets_px, pursuit_weight
        )
        if len(grid) < 3 or len(np.unique(grid_targets, axis=0)) != len(grid_targets):
            raise ValueError("Combined calibration requires at least three distinct grid targets")
        if len(pursuit) < 5:
            raise ValueError("Combined calibration requires at least five pursuit samples")
        index = np.arange(len(grid) + len(pursuit))
        boundaries = len(grid) + np.linspace(0, len(pursuit), 6).astype(int)
        splits = [
            (np.r_[index[:lo], index[hi:]], index[lo:hi])
            for lo, hi in zip(boundaries[:-1], boundaries[1:])
        ]
        return self._fit(
            np.vstack((grid, pursuit)),
            np.vstack((grid_targets, pursuit_targets)),
            np.r_[20 * grid_weights, pursuit_weights],
            splits,
            degrees=(2, 3),
        )

    def _fit(self, features, targets, weights, splits, degrees):
        best_error = float("inf")
        for degree in degrees:
            powers = [
                term
                for n in range(1, degree + 1)
                for term in combinations_with_replacement(range(4), n)
            ]
            prepared = [
                (
                    _prepared_split(features[tr], targets[tr], weights[tr], features[va], powers),
                    targets[va],
                )
                for tr, va in splits
            ]
            for alpha in ALPHA_GRID:
                errors = [
                    np.linalg.norm(
                        val @ _coefficients(gram, cross, alpha) + y_center - truth, axis=1
                    )
                    for (gram, cross, val, y_center, *_), truth in prepared
                ]
                score = float(np.concatenate(errors).mean())
                if score < best_error:
                    best_error = score
                    chosen = degree, float(alpha), powers
        degree, alpha, powers = chosen
        gram, cross, _, y_center, mean, scale, x_center = _prepared_split(
            features, targets, weights, features[:0], powers
        )
        coefficients = _coefficients(gram, cross, alpha)
        ratio = len(powers) / len(features)
        if ratio > 0.5:
            warnings.warn(
                f"gazetrack calibration: terms/sample ratio {ratio:.2f} exceeds 0.50",
                RuntimeWarning,
                stacklevel=3,
            )
        self._model = (mean, scale, powers, coefficients, y_center - x_center @ coefficients)
        self.degree, self.alpha, self.cv_error_px = degree, alpha, best_error
        self.n_poly_features, self.feature_sample_ratio = len(powers), ratio
        return self

    def predict(self, features):
        if self._model is None:
            raise RuntimeError("GazetrackCalibration is not fitted")
        features = np.asarray(features, dtype=np.float64)
        if (
            features.ndim not in (1, 2)
            or features.shape[-1] != 4
            or not np.isfinite(features).all()
        ):
            raise ValueError("Expected finite (4,) or (N, 4) angular features")
        mean, scale, powers, coefficients, offset = self._model
        result = _design(np.atleast_2d(features), mean, scale, powers) @ coefficients + offset
        return result[0] if features.ndim == 1 else result
