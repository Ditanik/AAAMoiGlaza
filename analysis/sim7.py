"""Статистика гейта p=1 vs p=2 (200 повторов) + оценка джиттера повторной
фиксации из самих данных прогона4 (внутри точки std медианы)."""
import json, sys, numpy as np
sys.path.insert(0, "/home/user/aaaglaza")
import gaze.calibration as C
from gaze.calibration import GazeCalibrator

run = json.load(open("/home/user/analysis/v2_run.json"))
pts = run["points"]
W, H = run["screen"]

def med(p):
    return tuple(np.median(np.asarray(p["samples"], float), axis=0))

fit = [(med(p), p["sx"], p["sy"]) for p in pts]

# ---1. Оценка джиттера: std внутри точки (individual samples) и ожидаемый
# std разности двух медиан по n сэмплов
stds_h, stds_v = [], []
for p in pts:
    a = np.asarray(p["samples"], float)
    stds_h.append(a[:, 0].std()); stds_v.append(a[:, 1].std())
n = np.mean([len(p["samples"]) for p in pts])
med_std_h = np.mean(stds_h) / np.sqrt(n)
med_std_v = np.mean(stds_v) / np.sqrt(n)
print(f"внутри точки: std_h={np.mean(stds_h):.4f} std_v={np.mean(stds_v):.4f}, n≈{n:.0f}")
print(f"std медианы:  h≈{med_std_h:.4f} v≈{med_std_v:.4f}")
print(f"разность двух медиан (fit vs val): σ≈{np.hypot(med_std_h, med_std_v)*np.sqrt(2):.4f}")
print("  (сверх этого — системный сдвиг повторной фиксации, неизвестен)\n")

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

def gate_stats(cal, jitter, trials=200, seed=7):
    rng = np.random.default_rng(seed)
    hits, means = [], []
    for _ in range(trials):
        dx, dy = [], []
        for (f, sx, sy) in fit:
            fq = tuple(np.asarray(f) + rng.normal(0, jitter, 4))
            px, py = cal.predict(*fq)
            dx.append(abs(px - sx)); dy.append(abs(py - sy))
        dx = np.array(dx); dy = np.array(dy)
        hits.append(np.mean((dx <= 0.075*W/2) & (dy <= 0.075*H/2)))
        means.append(np.hypot(dx, dy).mean())
    return np.mean(hits), np.mean(means)

c1, c2 = build(1), build(2)
print(f"{'jitter':>8} | {'p=1 hit':>16} | {'p=2 hit':>16}")
for j in (0.001, 0.002, 0.003, 0.004):
    h1, m1 = gate_stats(c1, j)
    h2, m2 = gate_stats(c2, j)
    print(f"{j:8.4f} | {h1:7.0%} ({m1:5.1f}px) | {h2:7.0%} ({m2:5.1f}px)")

# ---3. Слияние: merged-модель (fit+val) на свежей фиксации val+jitter
print("\nСлитая модель (fit+val) — использование сразу после калибровки:")
def build_merged(power, val_offset):
    orig = GazeCalibrator._idw
    GazeCalibrator._idw = make_idw(power)
    cal = GazeCalibrator(W, H)
    for (f, sx, sy) in fit:
        cal.start_point(sx, sy)
        for _ in range(15):
            cal.add_sample(*f)
        cal.end_point()
    rng = np.random.default_rng(3)
    items = []
    for (f, sx, sy) in fit:
        fs = [tuple(np.asarray(f) + val_offset + rng.normal(0, 0.0004, 4)) for _ in range(15)]
        items.append((fs, sx, sy))
    cal.merge_val_points(items)
    cal.fit()
    GazeCalibrator._idw = orig
    return cal

rng = np.random.default_rng(11)
for power in (1, 2):
    for off in (0.0, 0.002):
        cal = build_merged(power, np.array([off, off, 0, 0]))
        dx, dy = [], []
        for _ in range(50):
            for (f, sx, sy) in fit:
                fq = tuple(np.asarray(f) + np.array([off, off, 0, 0]) + rng.normal(0, 0.001, 4))
                px, py = cal.predict(*fq)
                dx.append(abs(px - sx)); dy.append(abs(py - sy))
        dx = np.array(dx); dy = np.array(dy)
        hit = np.mean((dx <= 0.075*W/2) & (dy <= 0.075*H/2))
        print(f"  p={power} сдвиг={off:.3f}: hit {hit:5.0%} mean {np.hypot(dx,dy).mean():5.1f}px")
