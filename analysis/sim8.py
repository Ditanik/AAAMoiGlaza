"""Честное сравнение p=1 vs p=2: степень закрепляется на инстансе,
одинаковые джиттер-выборки для обоих."""
import json, sys, numpy as np
sys.path.insert(0, "/home/user/aaaglaza")
import gaze.calibration as C
from gaze.calibration import GazeCalibrator

run = json.load(open("/home/user/analysis/v2_run.json"))
pts = run["points"]
W, H = run["screen"]
fit = [(tuple(np.median(np.asarray(p["samples"], float), axis=0)), p["sx"], p["sy"]) for p in pts]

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

def build(power, merged=False, val_shift=(0,0)):
    cal = GazeCalibrator(W, H)
    for (f, sx, sy) in fit:
        cal.start_point(sx, sy)
        for _ in range(15):
            cal.add_sample(*f)
        cal.end_point()
    if merged:
        rng = np.random.default_rng(3)
        items = []
        for (f, sx, sy) in fit:
            fs = [tuple(np.asarray(f) + np.array([*val_shift, 0, 0]) + rng.normal(0, 0.0004, 4)) for _ in range(15)]
            items.append((fs, sx, sy))
        cal.merge_val_points(items)
    cal.fit()
    cal._idw = make_idw(power).__get__(cal)  # закрепляем степень на инстансе
    return cal

# Одинаковые выборки джиттера для обоих power
rng = np.random.default_rng(7)
TRIALS = 200
jitters = {j: [[tuple(np.asarray(f) + rng.normal(0, j, 4)) for f, _, _ in fit] for _ in range(TRIALS)]
           for j in (0.001, 0.002, 0.003, 0.004)}

def gate(cal, jit_sets):
    hits, means = [], []
    for qs in jit_sets:
        dx, dy = [], []
        for q, (_, sx, sy) in zip(qs, fit):
            px, py = cal.predict(*q)
            dx.append(abs(px - sx)); dy.append(abs(py - sy))
        dx = np.array(dx); dy = np.array(dy)
        hits.append(np.mean((dx <= 0.075*W/2) & (dy <= 0.075*H/2)))
        means.append(np.hypot(dx, dy).mean())
    return np.mean(hits), np.mean(means)

c1, c2 = build(1), build(2)
print("ГЕЙТ (fit-модель, val = fit + jitter), 200 повторов, одни и те же выборки:")
print(f"{'jitter':>8} | {'p=1':>18} | {'p=2':>18}")
for j in (0.001, 0.002, 0.003, 0.004):
    h1, m1 = gate(c1, jitters[j])
    h2, m2 = gate(c2, jitters[j])
    print(f"{j:8.4f} | {h1:7.0%} ({m1:6.1f}px) | {h2:7.0%} ({m2:6.1f}px)")

# Слитая модель, свежая фиксация = val + сдвиг + шум (одинаковые выборки)
print("\nСлитая модель (fit+val), свежая фиксация с небольшим системным сдвигом:")
rng2 = np.random.default_rng(11)
for off in (0.0, 0.002, 0.004):
    qs = [[tuple(np.asarray(f) + np.array([off, off, 0, 0]) + rng2.normal(0, 0.001, 4)) for f, _, _ in fit] for _ in range(50)]
    row = []
    for power in (1, 2):
        cal = build(power, merged=True, val_shift=(off, off))
        h, m = gate(cal, qs)
        row.append(f"p={power}: {h:4.0%} ({m:5.1f}px)")
    print(f"  сдвиг={off:.3f} | " + " | ".join(row))

# Середины рёбер: p1 vs p2 vs линейное ожидание
feats = np.array([f for f, _, _ in fit]); tgts = np.array([[sx, sy] for _, sx, sy in fit], float)
e1, e2 = [], []
for i in range(len(feats)):
    d = np.linalg.norm((feats - feats[i]) / c1._scale, axis=1); d[i] = 1e9
    for _ in range(2):
        j = int(np.argmin(d)); d[j] = 1e9
        mid = (feats[i] + feats[j]) / 2; tgt_mid = (tgts[i] + tgts[j]) / 2
        p1 = c1.predict(*mid); p2 = c2.predict(*mid)
        e1.append(np.hypot(p1[0]-tgt_mid[0], p1[1]-tgt_mid[1]))
        e2.append(np.hypot(p2[0]-tgt_mid[0], p2[1]-tgt_mid[1]))
print(f"\nСередины рёбер (прокси клавиш): p=1 mean {np.mean(e1):.0f}/max {np.max(e1):.0f} px | "
      f"p=2 mean {np.mean(e2):.0f}/max {np.max(e2):.0f} px")
