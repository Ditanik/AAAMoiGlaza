import sys, json, math
import numpy as np
sys.path.insert(0, '/home/user/aaaglaza')
from gaze.calibration import GazeCalibrator, CalPoint, _IDW_EPS2

d = json.load(open('/home/user/analysis/v2_run.json'))
W, H = d['screen']
cal = GazeCalibrator(W, H)
for p in d['points']:
    cal.points.append(CalPoint(p['sx'], p['sy'], [tuple(s) for s in p['samples']]))
cal._rehydrate()

print(f"eps2={_IDW_EPS2}, active={cal._active.astype(int)}, scale={np.round(cal._scale,4)}")

# 1) self-test на реальном классе (со scaling)
print("\n=== Self-test (реальный IDW со scaling) ===")
errs = []
for p in cal.points:
    f = p.median_feat()
    pr = cal.predict(*f)
    e = math.hypot(pr[0]-p.sx, pr[1]-p.sy)
    errs.append(e)
print("errs:", [round(e,1) for e in errs], f"mean={np.mean(errs):.2f} px")

# 2) Симуляция дрейфа: val = fit + D, сравнение коррекций
#    (a) без коррекции  (b) input-shift D  (c) output-affine
def eval_pairs(cal, pairs):
    es = []
    for f, sx, sy in pairs:
        pr = cal.predict(*f)
        es.append(math.hypot(pr[0]-sx, pr[1]-sy))
    return np.array(es)

def fit_input_shift(cal, pairs):
    # D = median(f_val - f_fit) по соответствующим точкам
    # pairs: (f_val, sx, sy) — найдём якорь с таким же (sx,sy)
    D = []
    for f, sx, sy in pairs:
        for p in cal.points:
            if abs(p.sx-sx)<1 and abs(p.sy-sy)<1:
                fm = np.array(p.median_feat()); D.append(np.array(f)-fm); break
    return np.median(np.array(D), axis=0)

def fit_output_affine(cal, pairs):
    preds = np.array([cal.predict(*f) for f,_,_ in pairs])
    tgts = np.array([[sx,sy] for _,sx,sy in pairs])
    X = np.hstack([preds, np.ones((len(preds),1))])
    sol, *_ = np.linalg.lstsq(X, tgts, rcond=None)
    return sol

def apply_affine(cal, sol):
    orig = cal.predict
    def pred(h,v,nh=0.5,nv=0.5):
        p = orig(h,v,nh,nv)
        if p is None: return None
        r = np.array([p[0],p[1],1.0]) @ sol
        return float(r[0]), float(r[1])
    cal.predict = pred

rng = np.random.default_rng(7)
fit_f = [np.array(p.median_feat()) for p in cal.points]
tg = [(p.sx,p.sy) for p in cal.points]

for name, D in [("глобальный сдвиг", np.array([-0.0286,-0.0044])),
                ("сдвиг+шум/градиент", None)]:
    pairs = []
    for i,(f,(sx,sy)) in enumerate(zip(fit_f, tg)):
        if D is not None:
            dv = D
        else:
            # градиентный дрейф: сильнее внизу/справа (постура)
            dv = np.array([-0.03 + 0.01*(sy/H), -0.006 + 0.004*(sx/W)])
        fv = f + dv + rng.normal(0, 0.0006, 4)
        pairs.append((tuple(fv), sx, sy))
    e0 = eval_pairs(cal, pairs)
    # (b) input shift
    cal2 = GazeCalibrator.from_dict(cal.to_dict())
    Dfit = fit_input_shift(cal2, pairs)
    # применяем: сдвигаем якоря на +Dfit
    for p in cal2.points:
        arr = np.array(p.samples); arr[:,0]+=Dfit[0]; arr[:,1]+=Dfit[1]
        p.samples = [tuple(r) for r in arr]
    cal2._rehydrate()
    e1 = eval_pairs(cal2, pairs)
    # (c) output affine
    cal3 = GazeCalibrator.from_dict(cal.to_dict())
    sol = fit_output_affine(cal3, pairs)
    apply_affine(cal3, sol)
    e2 = eval_pairs(cal3, pairs)
    # (d) cascade: shift + affine
    cal4 = GazeCalibrator.from_dict(cal.to_dict())
    Df = fit_input_shift(cal4, pairs)
    for p in cal4.points:
        arr = np.array(p.samples); arr[:,0]+=Df[0]; arr[:,1]+=Df[1]
        p.samples = [tuple(r) for r in arr]
    cal4._rehydrate()
    sol4 = fit_output_affine(cal4, pairs)
    apply_affine(cal4, sol4)
    e3 = eval_pairs(cal4, pairs)
    def hit(e):
        # попадание в бокс: dx<=179, dy<=101 — тут approx по hypot нет; считаем строго позже
        return e
    print(f"\n=== {name} ===")
    print(f"  без коррекции:  mean={e0.mean():6.1f} max={e0.max():6.1f} errs={np.round(e0).astype(int).tolist()}")
    print(f"  input-shift:    mean={e1.mean():6.1f} max={e1.max():6.1f} errs={np.round(e1).astype(int).tolist()}")
    print(f"  output-affine:  mean={e2.mean():6.1f} max={e2.max():6.1f} errs={np.round(e2).astype(int).tolist()}")
    print(f"  cascade:        mean={e3.mean():6.1f} max={e3.max():6.1f} errs={np.round(e3).astype(int).tolist()}")

# 3) Строгий hit (бокс ±179 x, ±101 y) для каскада на градиентном дрейфе
print("\n=== Hit-rate в бокс (строго по осям) ===")
pairs = []
for i,(f,(sx,sy)) in enumerate(zip(fit_f, tg)):
    dv = np.array([-0.03 + 0.01*(sy/H), -0.006 + 0.004*(sx/W)])
    fv = f + dv + rng.normal(0, 0.0006, 4)
    pairs.append((tuple(fv), sx, sy))
for label, setup in [("без коррекции", lambda c: None),
                     ("каскад", 'cascade')]:
    calx = GazeCalibrator.from_dict(cal.to_dict())
    if setup == 'cascade':
        Df = fit_input_shift(calx, pairs)
        for p in calx.points:
            arr = np.array(p.samples); arr[:,0]+=Df[0]; arr[:,1]+=Df[1]
            p.samples = [tuple(r) for r in arr]
        calx._rehydrate()
        sol = fit_output_affine(calx, pairs)
        apply_affine(calx, sol)
    hits = 0
    for f, sx, sy in pairs:
        pr = calx.predict(*f)
        if abs(pr[0]-sx) <= 0.07*W and abs(pr[1]-sy) <= 0.07*H:
            hits += 1
    print(f"  {label}: {hits}/9 = {100*hits/9:.0f}%")
