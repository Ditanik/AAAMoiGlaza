"""p=1 vs p=2 для схемы «fit-модель, val = fit + jitter (повторная фиксация
после gap)». Реальный класс, реальные фичи прогона4, свой масштаб."""
import json, sys, numpy as np
sys.path.insert(0, "/home/user/aaaglaza")
import gaze.calibration as C
from gaze.calibration import GazeCalibrator

run = json.load(open("/home/user/analysis/v2_run.json"))
pts = run["points"]
W, H = run["screen"]

def med(p):
    a = np.asarray(p["samples"], float)
    return tuple(np.median(a, axis=0))

fit = [(med(p), p["sx"], p["sy"]) for p in pts]

def make_idw(power):
    def _idw(self, query, exclude=None):
        feats, targets = self._feats, self._targets
        if exclude is not None:
            mask = np.ones(len(feats), dtype=bool)
            mask[exclude] = False
            feats, targets = feats[mask], targets[mask]
        delta = feats - query
        delta[:, ~self._active] = 0.0
        d2 = np.sum((delta / self._scale) ** 2, axis=1)
        w = 1.0 / (d2 + C._IDW_EPS2) ** power
        xy = (w[:, None] * targets).sum(axis=0) / w.sum()
        return float(xy[0]), float(xy[1])
    return _idw

def build(power):
    orig = GazeCalibrator._idw
    GazeCalibrator._idw = make_idw(power)
    cal = GazeCalibrator(W, H)
    for (f, sx, sy) in fit:
        cal.start_point(sx, sy)
        for _ in range(15):
            cal.add_sample(*f)
        cal.end_point()
    cal.fit()
    GazeCalibrator._idw = orig
    return cal

def gate(cal, jitter, rng):
    dx, dy = [], []
    for (f, sx, sy) in fit:
        fq = tuple(np.asarray(f) + rng.normal(0, jitter, 4))
        px, py = cal.predict(*fq)
        dx.append(abs(px - sx)); dy.append(abs(py - sy))
    dx = np.array(dx); dy = np.array(dy)
    hit = np.mean((dx <= 0.075 * W / 2) & (dy <= 0.075 * H / 2))
    return hit, float(np.hypot(dx, dy).mean())

rng = np.random.default_rng(7)
c1, c2 = build(1), build(2)
print(f"{'jitter':>8} | {'p=1 hit':>8} {'p=1 mean':>9} | {'p=2 hit':>8} {'p=2 mean':>9}")
for j in (0.0005, 0.001, 0.002, 0.003, 0.005):
    h1, m1 = gate(c1, j, rng)
    h2, m2 = gate(c2, j, rng)
    print(f"{j:8.4f} | {h1:8.0%} {m1:8.1f}px | {h2:8.0%} {m2:8.1f}px")

# Середины рёбер (прокси клавиш): насколько каждая степень отклоняется от
# линейного ожидания (среднее целей двух якорей).
feats = np.array([f for f, _, _ in fit])
tgts = np.array([[sx, sy] for _, sx, sy in fit], float)
e1, e2 = [], []
for i in range(len(feats)):
    d = np.linalg.norm((feats - feats[i]) / c1._scale, axis=1)
    d[i] = 1e9
    for _ in range(2):
        j = int(np.argmin(d)); d[j] = 1e9
        mid = (feats[i] + feats[j]) / 2
        tgt_mid = (tgts[i] + tgts[j]) / 2
        p1 = c1.predict(*mid); p2 = c2.predict(*mid)
        e1.append(np.hypot(p1[0] - tgt_mid[0], p1[1] - tgt_mid[1]))
        e2.append(np.hypot(p2[0] - tgt_mid[0], p2[1] - tgt_mid[1]))
print(f"\nСередины рёбер (прокси клавиш), n={len(e1)}:")
print(f"  p=1: mean {np.mean(e1):.0f} px, max {np.max(e1):.0f}")
print(f"  p=2: mean {np.mean(e2):.0f} px, max {np.max(e2):.0f}")
