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
F = np.array([p.median_feat() for p in base.points])
GRID = [(p.sx, p.sy) for p in base.points]
QUART = [(0.31*W,0.31*H),(0.69*W,0.31*H),(0.31*W,0.69*H),(0.69*W,0.69*H)]
# OLS обратная карта для синтетических четвертей
A = np.hstack([np.array(GRID), np.ones((9,1))])
Mh,*_ = np.linalg.lstsq(A, F[:,0], rcond=None)
Mv,*_ = np.linalg.lstsq(A, F[:,1], rcond=None)
def feat_at(x,y):
    v1=np.array([x,y,1.0]); return np.array([v1@Mh, v1@Mv, 0.5, 0.5])

def box(pr, sx, sy): return abs(pr[0]-sx)<=0.07*W and abs(pr[1]-sy)<=0.07*H

class CalP(GazeCalibrator):
    P = 1
    def _idw(self, query, exclude=None):
        feats, targets = self._feats, self._targets
        if exclude is not None:
            m=np.ones(len(feats),bool); m[exclude]=False
            feats,targets=feats[m],targets[m]
        delta=feats-query; delta[:,~self._active]=0.0
        d2=np.sum((delta/self._scale)**2,axis=1)
        w=1.0/(d2+0.0004)**self.P
        xy=(w[:,None]*targets).sum(0)/w.sum()
        return float(xy[0]),float(xy[1])

def build(points, power, active4=False):
    c=CalP(W,H); c.P=power
    for p in points:
        c.points.append(CalPoint(p.sx,p.sy,list(p.samples)))
    c._rehydrate()
    if active4 and c._feats is not None:
        std=c._feats.std(axis=0); c._active=std>0.002; c._active[0]=c._active[1]=True
        c._scale=np.where(c._active,np.maximum(std,0.01),1.0)
    return c

rng=np.random.default_rng(3)
def make_val(kind, sigma=0.0):
    """13 val-точек:9 сетка +4 четверти. Возвращает (pairs, drifts)."""
    out=[]
    coords=GRID+QUART
    for i,(sx,sy) in enumerate(coords):
        if i<9: f0=F[i]
        else: f0=feat_at(sx,sy)
        if kind=="global": dv=np.array([-0.0286,-0.0044])
        elif kind=="gradient": dv=np.array([-0.035+0.014*(sx/W), -0.008+0.005*(sy/H)])
        elif kind=="noisy": dv=np.array([rng.normal(0,0.011), rng.normal(0,0.0035)])
        elif kind=="real": dv=np.array([-0.0286+ rng.normal(0,0.008), -0.0044+rng.normal(0,0.003)])
        f=f0+np.array([dv[0],dv[1],0,0])+rng.normal(0,0.0006,4)
        out.append((tuple(f), sx, sy))
    return out

def gate_loo(fit_points, pairs, val_pts, power, active4, jitter=0.0, which="grid"):
    """LOO по слитой модели: fit + val_pts, исключая val_pts[k] для пары k."""
    errs=[]; hits=0
    idxs = range(9) if which=="grid" else range(9,13)
    for k in idxs:
        pts = list(fit_points) + [vp for j,vp in enumerate(val_pts) if j!=k]
        c = build(pts, power, active4)
        feat = np.array(pairs[k][0]) + (rng.normal(0,jitter,4) if jitter>0 else 0)
        pr = c.predict(*feat)
        sx,sy = pairs[k][1], pairs[k][2]
        e=math.hypot(pr[0]-sx,pr[1]-sy); errs.append(e)
        if box(pr,sx,sy): hits+=1
    return np.array(errs), hits

def merged_eval(fit_points, pairs, val_pts, power, active4, which="grid"):
    """Полная слитая модель на своих val-точках (near-circular, верхняя граница)."""
    errs=[]; hits=0
    idxs = range(9) if which=="grid" else range(9,13)
    c = build(list(fit_points)+list(val_pts), power, active4)
    for k in idxs:
        pr=c.predict(*pairs[k][0]); sx,sy=pairs[k][1],pairs[k][2]
        e=math.hypot(pr[0]-sx,pr[1]-sy); errs.append(e)
        if box(pr,sx,sy): hits+=1
    return np.array(errs), hits

print(f"{'сценарий':<10} {'p':>2} {'nh4':>4} | {'гейт LOO':^22} | {'четверти LOO':^22} | {'гейт+дрожание0.0025':^20}")
for kind in ["global","gradient","noisy","real"]:
    for power in (1,2):
        for active4 in (False,True):
            pairs = make_val(kind)
            fit_points = base.points
            val_pts = [CalPoint(sx,sy,[med]) for med,sx,sy in pairs]
            ge,gh = gate_loo(fit_points, pairs, val_pts, power, active4, jitter=0.0, which="grid")
            qe,qh = gate_loo(fit_points, pairs, val_pts, power, active4, jitter=0.0, which="quart")
            je,jh = gate_loo(fit_points, pairs, val_pts, power, active4, jitter=0.0025, which="grid")
            print(f"{kind:<10} {power:>2} {str(active4):>4} | {100*gh/9:5.0f}% m={ge.mean():6.1f} M={ge.max():5.1f} | "
                  f"{100*qh/4:5.0f}% m={qe.mean():6.1f} M={qe.max():5.1f} | {100*jh/9:5.0f}% m={je.mean():5.1f}")

# также: полная слитая модель (upper bound) и raw fit-only для сравнения на real
print("\nВерхняя граница (слитая модель на своих точках), сценарий real:")
pairs = make_val("real")
val_pts = [CalPoint(sx,sy,[med]) for med,sx,sy in pairs]
for power in (1,2):
    ge,gh = merged_eval(base.points, pairs, val_pts, power, False, "grid")
    qe,qh = merged_eval(base.points, pairs, val_pts, power, False, "quart")
    print(f"  p={power}: сетка {100*gh/9:.0f}% m={ge.mean():.1f} | четверти {qh}/4 m={qe.mean():.1f}")
# fit-only (как прогон4) для калибровки масштаба
print("\nFit-only (без коррекции), real:")
for power in (1,2):
    c=build(base.points,power)
    errs=[];hits=0
    for f,sx,sy in pairs[:9]:
        pr=c.predict(*f); e=math.hypot(pr[0]-sx,pr[1]-sy); errs.append(e)
        if box(pr,sx,sy): hits+=1
    print(f"  p={power}: сетка {100*hits/9:.0f}% m={np.mean(errs):.1f} errs={np.round(errs).astype(int).tolist()}")
