"""Normalized gaze, head motion and independent target scoring."""
import numpy as np


def eye(iris, a, b):
    # Project both axes into the eye's coordinate system (invariant to roll).
    axis = np.subtract(b, a)
    if axis[0] < 0:
        axis = -axis
    d = np.subtract(iris, np.add(a, b) / 2)
    return np.array([axis @ d, [-axis[1], axis[0]] @ d]) / max(axis @ axis, 1)


def observe(landmarks, shape, pose):
    from gaze.features import extract_eye_features
    if landmarks is None or pose is None:
        return None
    f = extract_eye_features(landmarks, shape, pose=pose)
    if f is None or f.ear < .16:
        return None
    def xy(i):
        p = landmarks[i]
        return np.array([p.x * shape[1], p.y * shape[0]])
    for a,b,top,bottom in ((33,133,159,145),(362,263,386,374)):
        if np.linalg.norm(xy(top)-xy(bottom)) < .135*np.linalg.norm(xy(a)-xy(b)):
            return None
    eyes = [eye(np.mean([xy(k) for k in range(i, i+5)], axis=0), xy(a), xy(b))
            for i, a, b in [(468, 33, 133), (473, 362, 263)]]
    delta = xy(263) - xy(33)
    v = np.r_[np.mean(eyes, axis=0), f.nose_norm, pose[:2], pose[2],
              np.arctan2(delta[1], delta[0]), f.v_ratio, eyes[0]-eyes[1]]
    return v if np.isfinite(v).all() else None


# Feature order: eyes, nose, yaw/pitch, translation in cm, roll.
FLOOR = np.array([.015, .009, .04, .04, .07, .07, 3, 3, 4, .08, .045, .015, .015])


class Model:
    def __init__(self, x, y):
        x, y = np.asarray(x), np.asarray(y)
        self.center = x.mean(0)
        self.scale = np.maximum(x.std(0), FLOOR[:x.shape[1]])
        z = (x - self.center) / self.scale
        self.low, self.high = z.min(0), z.max(0)
        self.bias = y.mean(0)
        # Penalize pose terms more heavily when there is little pose variation.
        reg = np.diag([.08, .08] + [.45] * (x.shape[1]-2))
        w = np.ones(len(x))
        for _ in range(4):
            self.coef = np.linalg.solve(z.T @ (w[:, None]*z) + reg,
                                         z.T @ (w[:, None]*(y-self.bias)))
            err = np.linalg.norm(z @ self.coef + self.bias - y, axis=1)
            w = np.minimum(1, max(.055, 1.6*np.median(err)) / (err + 1e-8))

    def predict(self, x):
        return ((x-self.center)/self.scale) @ self.coef + self.bias

    def supported(self, x):
        p = ((x-self.center)/self.scale)[2:]
        return bool(np.all((p >= self.low[2:]-.85) & (p <= self.high[2:]+.85)))


def cell(p):
    x, y = p
    if not (0 <= x < 1 and .13 <= y < 1):
        return None
    return int(x*3) + 3*int((y-.13)/.29)


def stable(frames):
    if len(frames) < 3 or frames[-1][0]-frames[0][0] < .09:
        return False
    a = np.array([v for t, v in frames])
    return bool(np.all(np.ptp(a[:, 2:10], axis=0) <
                       [.036, .036, .082, .082, 2.4, 2.4, 3.2, .085]))


def select(frames, model):
    if not stable(frames):
        return None
    a = np.asarray([v for t, v in frames])
    if not model.supported(a[-1]):
        return None
    points = model.predict(a)
    p = np.median(points, axis=0)
    k = cell(p)
    if k is None or np.mean([cell(q) == k for q in points]) < .75:
        return None
    return k
