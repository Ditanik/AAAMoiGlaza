"""Compact eye descriptors for personalized regression, in camera coordinates."""

import cv2
import numpy as np


# Image-left eye first; corners and lid samples run from image left to right.
_EYES = (
    (33, 133, (160, 159, 158), (144, 145, 153)),
    (362, 263, (385, 386, 387), (380, 374, 373)),
)
_PATCH_WIDTH, _PATCH_HEIGHT = 32, 18
_APPEARANCE_WIDTH, _APPEARANCE_HEIGHT = 8, 3
_X, _Y = np.meshgrid(
    (np.arange(_PATCH_WIDTH, dtype=np.float32) + 0.5) / _PATCH_WIDTH - 0.5,
    ((np.arange(_PATCH_HEIGHT, dtype=np.float32) + 0.5) / _PATCH_HEIGHT - 0.5) * 0.48,
)
_PER_EYE = _APPEARANCE_WIDTH * _APPEARANCE_HEIGHT + 5
FEATURE_COUNT = len(_EYES) * _PER_EYE
_LIGHT_SIGMA_X, _LIGHT_SIGMA_Y = 7, 5
_PAD_X, _PAD_Y = 4 * _LIGHT_SIGMA_X, 4 * _LIGHT_SIGMA_Y


def _eye_features(frame, eye):
    a, b = eye[:2]
    across = b - a
    width = np.linalg.norm(across)
    if width < 10:
        return None

    center = (a + b) / 2
    across /= width
    down = np.array([-across[1], across[0]])
    lid = (eye[2:] - center) @ np.column_stack((across, down)) / width
    corners = np.array([[-0.5, 0.0], [0.5, 0.0]])
    upper = np.vstack((corners[0], lid[:3], corners[1]))
    lower = np.vstack((corners[0], lid[3:], corners[1]))
    if np.any(np.diff(upper[:, 0]) <= 0) or np.any(np.diff(lower[:, 0]) <= 0):
        return None

    # Keep the sampling grid independent of moving lids. Use them only for
    # coarse geometry and to keep the darkness estimate away from lashes/skin.
    top = np.interp(_X[0], upper[:, 0], upper[:, 1])
    bottom = np.interp(_X[0], lower[:, 0], lower[:, 1])
    central = np.abs(_X[0]) < 0.25
    gap = bottom - top
    aperture = np.mean(gap[central])
    if not 0.035 <= aperture <= 0.5:
        return None
    lid_center = np.mean((top[central] + bottom[central]) / 2)

    map_x = np.asarray(center[0] + width * (_X * across[0] + _Y * down[0]), np.float32)
    map_y = np.asarray(center[1] + width * (_X * across[1] + _Y * down[1]), np.float32)
    height, frame_width = frame.shape[:2]
    if (
        map_x.min() < 0 or map_x.max() > frame_width - 1
        or map_y.min() < 0 or map_y.max() > height - 1
    ):
        return None

    bgr = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(bgr.astype(np.float32), cv2.COLOR_BGR2GRAY)
    # Subtract a broad illumination estimate, then use a robust local contrast
    # scale with a floor so that low-contrast sensor noise stays low contrast.
    # Odd reflection lets smooth lighting slopes continue at the crop edges.
    padded = np.pad(gray, ((_PAD_Y, _PAD_Y), (_PAD_X, _PAD_X)), "reflect", reflect_type="odd")
    light = cv2.GaussianBlur(padded, (0, 0), sigmaX=_LIGHT_SIGMA_X, sigmaY=_LIGHT_SIGMA_Y)
    detail = gray - light[_PAD_Y:-_PAD_Y, _PAD_X:-_PAD_X]
    dark, bright = np.percentile(detail, (10, 90))
    span = max(bright - dark, 12.0)
    contrast = np.clip((detail - (dark + bright) / 2) / span, -1.0, 1.0)
    appearance = cv2.resize(
        contrast, (_APPEARANCE_WIDTH, _APPEARANCE_HEIGHT), interpolation=cv2.INTER_AREA
    )

    margin = 0.15 * np.maximum(gap, 0)
    support = np.clip(
        np.minimum(_Y - (top + margin), (bottom - margin) - _Y) / 0.025, 0, 1
    )
    centroid_x = centroid_y = strength = 0.0
    interior = support > 0.25
    if np.any(interior):
        reference = np.percentile(detail[interior], 75)
        weight = support * np.clip((reference - detail - 2) / span, 0, 1) ** 2
        mass = weight.sum()
        if mass > 0:
            strength = min(float(np.sqrt(mass / support.sum())) / 0.20, 1.0)
            centroid_x = strength * np.sum(weight * _X) / mass
            centroid_y = strength * np.sum(weight * _Y) / mass
    return np.concatenate(
        (appearance.ravel(), [centroid_x, centroid_y, strength, aperture, lid_center])
    )


def extract(frame, points):
    """Return a float32 vector of ``FEATURE_COUNT`` (58) values, or None.

    ``frame`` is the full uint8 BGR image; ``points`` is a MediaPipe Nx2
    array in that image's pixel coordinates. Iris landmarks are not needed.
    Eyes are ordered by MediaPipe corner pairs (33, 133), then (362, 263).

    Each eye contributes 24 contrast-corrected appearance values (3 rows by
    8 columns, row-major), followed by darkness centroid x, y, strength,
    mean central lid aperture and mean central lid midpoint y. The origin
    is the corner midpoint, +x follows the corners and +y is perpendicular
    toward image down for an upright face. Distances are in intercorner
    widths; centroid offsets are attenuated by strength (0..1) and are
    zero when no dark region is found. Both eyes must be usable.
    """
    if (
        not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
        or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0
        or not isinstance(points, np.ndarray) or points.ndim != 2
        or points.shape[1] != 2 or len(points) <= 387 or points.dtype.kind not in "iuf"
    ):
        return None

    frame_limit = np.array(frame.shape[1::-1]) - 1
    features = []
    for left, right, upper, lower in _EYES:
        eye = points[[left, right, *upper, *lower]].astype(float)
        if not np.isfinite(eye).all() or np.any(eye < 0) or np.any(eye > frame_limit):
            return None
        values = _eye_features(frame, eye)
        if values is None:
            return None
        features.append(values)
    return np.concatenate(features).astype(np.float32)
