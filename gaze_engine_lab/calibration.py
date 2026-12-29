"""Time-based capture gates and screen mappings. No test samples enter fit()."""

from functools import lru_cache
import numpy as np
from gaze_desktop.calibration import stable_fixation_frames
from gaze_desktop.models import Point, fit, _model_dict, _read_model

GRID = [
    (0.5, 0.5),
    (0.09, 0.12),
    (0.91, 0.88),
    (0.91, 0.12),
    (0.09, 0.88),
    (0.5, 0.12),
    (0.09, 0.5),
    (0.91, 0.5),
    (0.5, 0.88),
]
EXTENDED = GRID + [(0.29, 0.32), (0.71, 0.68), (0.71, 0.32), (0.29, 0.68)]
POSE = GRID + [(0.28, 0.5), (0.72, 0.5), (0.5, 0.31), (0.5, 0.69)]
CHECK = [
    (0.18, 0.22),
    (0.79, 0.76),
    (0.81, 0.24),
    (0.19, 0.78),
    (0.56, 0.43),
    (0.39, 0.21),
    (0.82, 0.61),
    (0.61, 0.79),
    (0.18, 0.39),
]
PATHS = [
    ((0.08, y), (0.92, y)) if i % 2 == 0 else ((0.92, y), (0.08, y))
    for i, y in enumerate((0.13, 0.50, 0.87))
] + [
    ((x, 0.90), (x, 0.10)) if i % 2 == 0 else ((x, 0.10), (x, 0.90))
    for i, x in enumerate((0.86, 0.50, 0.14))
]


class Fixation:
    def __init__(self, start):
        self.start = self.last = start
        self.window = []
        self.message = "Смотрите в центр мишени"

    def push(self, t, geometry, features):
        if t <= self.last or t - self.start < 0.55:
            return
        if t - self.last > 0.55 or features is None or geometry is None:
            self.window.clear()
        self.last = t
        if geometry is None:
            self.message = "Лицо не видно — вернитесь в кадр"
            return
        if features is None:
            self.message = "Глаза не видны — смотрите на цель и проверьте свет"
            return
        w = self.window
        w.append((t, geometry, features))
        # Keep one extra frame at low frame rates (about 7.5 FPS): a single
        # noisy frame is excluded by stable_fixation_frames while the seven
        # clean frames still have to cover 0.72 s. Two noisy frames in the
        # eight-frame window are still rejected.
        while len(w) > 8 and t - w[1][0] >= 0.72:
            w.pop(0)
        self.message = f"Сбор {min(100, int(100 * min(len(w) / 7, (t - w[0][0]) / 0.72)))}%"
        if len(w) < 7 or t - w[0][0] < 0.72:
            return
        g = np.array([r[1] for r in w],float)
        clean = stable_fixation_frames(g)
        if clean is None and g.shape[1:] == (10,) and np.isfinite(g).all():
            # A smooth small translation during a fixation is not a glance.
            # Remove only a bounded linear trend for the pose stability test;
            # keep the raw iris coordinates, timestamps and training vectors.
            t_rel = np.array([r[0] for r in w])
            t_rel = (t_rel-t_rel.mean()) / np.ptp(t_rel)
            slope = t_rel @ g[:,4:] / (t_rel @ t_rel)
            if np.all(abs(slope) <= [.10,.10,.10,.045,.045,.025]):
                g = g.copy()
                g[:,4:] -= t_rel[:,None]*slope
                clean = stable_fixation_frames(g)
        if clean is None:
            self.message = "Смотрите на цель ещё немного"
            return
        mask = [np.any(np.all(clean == row, axis=1)) for row in g]
        kept = [row for row, valid in zip(w, mask) if valid]
        if kept[-1][0] - kept[0][0] < 0.65:
            self.message = "Удерживайте взгляд на цели ещё немного"
            return
        return np.array([r[2] for r in kept])


def ridge(x, y, penalty):
    x, y = np.asarray(x), np.asarray(y)
    center, offset = x.mean(0), y.mean(0)
    scale = np.maximum(x.std(0), 1e-6)
    z = (x - center) / scale / np.sqrt(x.shape[1])
    coef = z.T @ np.linalg.solve(z @ z.T + penalty * np.eye(len(z)), y - offset)
    weights = coef / scale[:, None] / np.sqrt(x.shape[1])
    return dict(
        weights=weights.tolist(), center=center.tolist(), offset=offset.tolist(), penalty=penalty
    )


@lru_cache(maxsize=1)
def _svr(payload):
    from .gf import NativeCalibration

    return NativeCalibration.loads(payload)


def predict(model, x):
    if "personal" in model:
        from .personal import estimate
        base = estimate(model,x)
        if "_net" in model:
            return .75*base + .25*model["_net"].predict(x)
        return base
    if "svr" in model:
        return _svr(model["svr"]).predict(x)
    if "gazetrack" in model:
        from .community_calibration import GazetrackCalibration

        mapper = GazetrackCalibration()
        mapper._model = tuple(
            [tuple(term) for term in v] if i == 2 else np.asarray(v)
            for i, v in enumerate(model["gazetrack"])
        )
        return mapper.predict(x) / model["screen"]
    if "native" in model:
        return _read_model(model["native"]).predict_many(np.atleast_2d(x), clipped=False)[0]
    return (np.asarray(x) - model["center"]) @ model["weights"] + model["offset"]


def train(groups, targets, native=False):
    if len(groups) != len(targets) or len(groups) < 9 or min(map(len, groups)) < 7:
        raise ValueError("Недостаточно фиксаций")
    x = np.array([np.median(g, 0) for g in groups])
    if not np.isfinite(x).all() or np.linalg.matrix_rank(x - x.mean(0)) < 2:
        raise ValueError("Признаки не меняются по двум осям. Повторите калибровку.")
    if native == "GF":
        from .gf import NativeCalibration

        rows = np.vstack(groups)
        labels = np.repeat(targets, list(map(len, groups)), axis=0)
        return {"svr": NativeCalibration().fit(rows, labels).dumps()}
    if isinstance(native, dict):
        from .community_calibration import GazetrackCalibration

        screen = native["screen"]
        mapper = GazetrackCalibration().fit(x, np.asarray(targets) * screen)
        return dict(
            gazetrack=[
                v if i == 2 else np.asarray(v).tolist() for i, v in enumerate(mapper._model)
            ],
            screen=screen,
        )
    if native:
        if x.shape[1] != 10:
            raise ValueError("Штатная модель AAAMoiGlaza требует 10 признаков")
        points = [Point(t, g) for t, g in zip(targets, groups)]
        return {"native": _model_dict(fit(points, "pose"))}
    return ridge(x, targets, 0.15)


def fit_paths(blocks):
    """Each sample: feature vector and actual displayed positions at 3 lags."""
    if len(blocks) != len(PATHS) or min(map(len, blocks)) < 12:
        raise ValueError("Не все проходы измерены")
    # Equal weight per pass; cap matrix size on fast cameras.
    n = min(24, min(map(len, blocks)))
    samples = [b[i] for b in blocks for i in np.linspace(0, len(b) - 1, n, dtype=int)]
    x = np.array([s[0] for s in samples])
    if np.linalg.matrix_rank(x - x.mean(0)) < 2:
        raise ValueError("Недостаточно изменений направления взгляда")
    labels = np.array([s[1] for s in samples])
    ids = np.repeat(np.arange(len(blocks)), n)
    choices = []
    for j, lag in enumerate((0, 0.12, 0.24)):
        y = labels[:, j]
        for penalty in (0.1, 1.0, 5.0):
            errors = []
            for i in range(len(blocks)):
                train_mask = ids != i
                model = ridge(x[train_mask], y[train_mask], penalty)
                errors.extend(
                    np.linalg.norm(predict(model, x[~train_mask]) - y[~train_mask], axis=1)
                )
            choices.append((float(np.mean(errors)), lag, penalty, j))
    score, lag, penalty, j = min(choices)
    return dict(ridge(x, labels[:, j], penalty), lag_s=lag, cv_error=score)
