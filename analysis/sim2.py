import sys, json, math
import numpy as np
sys.path.insert(0, '/home/user/aaaglaza')
from gaze.calibration import GazeCalibrator, CalPoint

d = json.load(open('/home/user/analysis/v2_run.json'))
W, H = d['screen']
base = GazeCalibrator(W, H)
for p in d['points']:
    base.points.append(CalPoint(p['sx'], p['sy'], [tuple(s) for s in p['samples']]))
base._rehydrate()

GRID = [(p.sx, p.sy) for p in base.points]
QX, QY = (0.31, 0.69), (0.31, 0.69)
QUART = [(ax*W, ay*H) for ay in QY for ax in QX]  # TL,TR,BL,BR порядок как в app? app: (0.31,0.31),(0.69,0.31),(0.31,0.69),(0.69,0.69)
QUART = [(0.31*W,0.31*H),(0.69*W,0.31*H),(0.31*W,0.69*H),(0.69*W,0.69*H)]

# истинные признаки на четвертях: OLS обратной карты (x,y)->(h,v) по9 точкам
F = np.array([p.median_feat() for p in base.points])
XY = np.array(GRID)
A = np.hstack([XY, np.ones((9,1))])
Mh, *_ = np.linalg.lstsq(A, F[:,0], rcond=None)
Mv, *_ = np.linalg.lstsq(A, F[:,1], rcond=None)
def feat_at(x,y):
    v1 = np.array([x,y,1.0])
    return np.array([v1@Mh, v1@Mv, 0.5, 0.5])

def box_hit(pr, sx, sy):
    return abs(pr[0]-sx) <= 0.07*W and abs(pr[1]-sy) <= 0.07*H

def evaluate(cal, pairs):
    es = []; hits = 0
    for f, sx, sy in pairs:
        pr = cal.predict(*f)
        e = math.hypot(pr[0]-sx, pr[1]-sy)
        es.append(e); hits += box_hit(pr, sx, sy)
    return np.array(es), hits

def clone(cal): return GazeCalibrator.from_dict(cal.to_dict())

def apply_input_shift(cal, D):
    for p in cal.points:
        arr = np.array(p.samples, dtype=float)
        arr[:,0] += D[0]; arr[:,1] += D[1]
        p.samples = [tuple(r) for r in arr]
    cal._rehydrate()

def fit_input_shift(cal, pairs):
    Ds = []
    for f, sx, sy in pairs:
        for p in cal.points:
            if abs(p.sx-sx) < 1 and abs(p.sy-sy) < 1:
                Ds.append(np.array(f[:2]) - np.array(p.median_feat()[:2]))
                break
    return np.median(np.array(Ds), axis=0)

def fit_output_affine(cal, pairs):
    preds = np.array([cal.predict(*f) for f,_,_ in pairs])
    tg = np.array([[sx,sy] for _,sx,sy in pairs])
    X = np.hstack([preds, np.ones((len(preds),1))])
    sol, *_ = np.linalg.lstsq(X, tg, rcond=None)
    return sol

def apply_affine(cal, sol):
    orig = cal.predict
    def pred(h,v,nh=0.5,nv=0.5):
        p = orig(h,v,nh,nv)
        if p is None: return None
        r = np.array([p[0],p[1],1.0]) @ sol
        return float(r[0]), float(r[1])
    cal.predict = pred

def drift_at(sx, sy, kind):
    if kind == "global":
        return np.array([-0.0286, -0.0044])
    # градиентный: сильнее слева-снизу (постура/наклон)
    return np.array([-0.035 + 0.014*(sx/W), -0.008 + 0.005*(sy/H)])

rng = np.random.default_rng(11)

def make_val(kind, noise=0.0006):
    """val-пары: (feat4, sx, sy) для9 сеточных +4 четверти."""
    out = []
    for sx, sy in GRID:
        i = GRID.index((sx,sy))
        fv = F[i] + np.array([*drift_at(sx,sy,kind), 0, 0]) + rng.normal(0, noise, 4)
        out.append((tuple(fv), sx, sy))
    qfeat = []
    for sx, sy in QUART:
        fv = feat_at(sx,sy) + np.array([*drift_at(sx,sy,kind), 0, 0]) + rng.normal(0, noise, 4)
        out.append((tuple(fv), sx, sy))
    return out

def report(label, cal, grid_pairs, quart_pairs):
    ge, gh = evaluate(cal, grid_pairs)
    qe, qh = evaluate(cal, quart_pairs)
    print(f"  {label:<28} сетка: {100*gh/9:3.0f}% mean={ge.mean():6.1f} max={ge.max():6.1f} | "
          f"четверти: {100*qh/4:3.0f}% mean={qe.mean():6.1f}")

for kind in ["global", "gradient"]:
    print(f"\n########## Дрейф: {kind} ##########")
    val = make_val(kind)
    gp, qp = val[:9], val[9:]

    # 1) без коррекции
    report("без коррекции", clone(base), gp, qp)

    # 2) input-shift (медиана разностей, fit по9 сеточным)
    c = clone(base); D = fit_input_shift(c, gp); apply_input_shift(c, D)
    print(f"  (D_hat = {D[0]:+.4f}, {D[1]:+.4f}; истина ~ {drift_at(0,0,kind)[0]:+.4f}, {drift_at(0,0,kind)[1]:+.4f})")
    report("input-shift", c, gp, qp)

    # 3) output-affine
    c = clone(base); sol = fit_output_affine(c, gp); apply_affine(c, sol)
    report("output-affine", c, gp, qp)

    # 4) каскад
    c = clone(base); D = fit_input_shift(c, gp); apply_input_shift(c, D)
    sol = fit_output_affine(c, gp); apply_affine(c, sol)
    report("каскад shift+affine", c, gp, qp)

    # 5) честность input-shift: LOO по9 (сдвиг по8, эвал на1)
    loo_es = []
    for k in range(9):
        c = clone(base)
        sub = [gp[j] for j in range(9) if j != k]
        D = fit_input_shift(c, sub); apply_input_shift(c, D)
        e, _ = evaluate(c, [gp[k]])
        loo_es.append(e[0])
    print(f"  input-shift LOO (честный): mean={np.mean(loo_es):.1f} max={np.max(loo_es):.1f} "
          f"errs={np.round(loo_es).astype(int).tolist()}")

    # 6) LOO-shift на четвертях = честная генерализация
    c = clone(base); D = fit_input_shift(c, gp); apply_input_shift(c, D)
    qe, qh = evaluate(c, qp)
    print(f"  четверти под shift (D по сетке, не видели четвертей): {qh}/4, errs={np.round(qe).astype(int).tolist()}")

# power IDW: p=1 (текущий) vs p=2
print("\n########## Power IDW на дрейфе gradient ##########")
class CalP(GazeCalibrator):
    P = 2
    def _idw(self, query, exclude=None):
        feats, targets = self._feats, self._targets
        if exclude is not None:
            m = np.ones(len(feats), bool); m[exclude] = False
            feats, targets = feats[m], targets[m]
        delta = feats - query
        delta[:, ~self._active] = 0.0
        d2 = np.sum((delta/self._scale)**2, axis=1)
        w = 1.0/(d2 + 0.0004)**self.P
        xy = (w[:,None]*targets).sum(0)/w.sum()
        return float(xy[0]), float(xy[1])

def clonep(cal):
    c = CalP(cal.screen_w, cal.screen_h)
    c.__class__.P = Pval
    for p in cal.points:
        c.points.append(CalPoint(p.sx, p.sy, list(p.samples)))
    c._rehydrate()
    return c

for Pval in (1, 2):
    val = make_val("gradient")
    gp, qp = val[:9], val[9:]
    # self-test
    st = []
    for p in base.points:
        c = clonep(base); pr = c.predict(*p.median_feat())
        st.append(math.hypot(pr[0]-p.sx, pr[1]-p.sy))
    # LOO
    loo = []
    for i in range(9):
        c = clonep(base)
        q = np.asarray(base.points[i].median_feat())
        x,y = c._idw(q, exclude=i)
        loo.append(math.hypot(x-base.points[i].sx, y-base.points[i].sy))
    # с дрейфом и shift-коррекцией
    c = clonep(base); D = fit_input_shift(c, gp); apply_input_shift(c, D)
    ge, gh = evaluate(c, gp); qe, qh = evaluate(c, qp)
    print(f"  p={Pval}: self={np.mean(st):5.2f}px LOO={np.mean(loo):6.1f}px | "
          f"shift+дрейф: сетка {100*gh/9:3.0f}% mean={ge.mean():5.1f} | четверти {qh}/4 mean={qe.mean():5.1f}")

# Форензика прогона4: насколько ошибки [70..225] объяснимы глобальным сдвигом
print("\n########## Форензика прогона4 (реальный класс, только величины) ##########")
obs = np.array(d['stats']['loo_errs'])
def pred_mags(D):
    out = []
    for i,(sx,sy) in enumerate(GRID):
        fv = F[i] + np.array([D[0], D[1], 0, 0])
        pr = base.predict(*fv)
        out.append(math.hypot(pr[0]-sx, pr[1]-sy))
    return np.array(out)
best = None
for dh in np.linspace(-0.06, 0.02, 81):
    for dv in np.linspace(-0.03, 0.01, 41):
        m = pred_mags((dh,dv))
        s = np.sum((m - obs)**2)
        if best is None or s < best[0]: best = (s, dh, dv)
s, dh, dv = best
m = pred_mags((dh,dv))
print(f"лучший глобальный D=({dh:+.4f},{dv:+.4f}) -> предсказанные величины {np.round(m).astype(int).tolist()}")
print(f"наблюдаемые                                    {np.round(obs).astype(int).tolist()}")
print(f"rms несогласования = {np.sqrt(np.mean((m-obs)**2)):.1f} px (мало => ошибки объяснимы глобальным дрейфом)")
# достижимый результат после коррекции глобальным D (если дрейф был глобальным): остаток ~ шум
