"""Финал: честные гейты + использование на случайных позициях (клавиши)."""
import sys, json, math
import numpy as np
sys.path.insert(0, '/home/user/aaaglaza')
from gaze.calibration import GazeCalibrator, CalPoint

d = json.load(open('/home/user/analysis/v2_run.json'))
W, H = d['screen']
RAW = GazeCalibrator(W, H)
for p in d['points']:
    RAW.points.append(CalPoint(p['sx'], p['sy'], [tuple(s) for s in p['samples']]))
RAW._rehydrate()
F = np.array([p.median_feat() for p in RAW.points])
GRID = [(p.sx, p.sy) for p in RAW.points]
QUART = [(0.31*W,0.31*H),(0.69*W,0.31*H),(0.31*W,0.69*H),(0.69*W,0.69*H)]
A = np.hstack([np.array(GRID), np.ones((9,1))])
Mh,*_ = np.linalg.lstsq(A, F[:,0], rcond=None)
Mv,*_ = np.linalg.lstsq(A, F[:,1], rcond=None)
def feat_at(x,y):
    v1=np.array([x,y,1.0]); return np.array([v1@Mh, v1@Mv, 0.5, 0.5])
def box(pr,sx,sy): return abs(pr[0]-sx)<=0.07*W and abs(pr[1]-sy)<=0.07*H

def drift_of(kind,sx,sy,rng):
    if kind=="none": return np.zeros(2)
    if kind=="global": return np.array([-0.0286,-0.0044])
    if kind=="gradient": return np.array([-0.035+0.014*(sx/W),-0.008+0.005*(sy/H)])
    if kind=="run4": return np.array([-0.0286+rng.normal(0,0.008),-0.0044+rng.normal(0,0.0035)])
    if kind=="wild": return np.array([rng.normal(0,0.016),rng.normal(0,0.007)])

def make_val(kind,rng,noise=0.0006):
    out=[]
    for i,(sx,sy) in enumerate(GRID):
        f=F[i]+np.array([*drift_of(kind,sx,sy,rng),0,0])+rng.normal(0,noise,4)
        out.append((tuple(f),sx,sy))
    for sx,sy in QUART:
        f=feat_at(sx,sy)+np.array([*drift_of(kind,sx,sy,rng),0,0])+rng.normal(0,noise,4)
        out.append((tuple(f),sx,sy))
    return out

def D_med(pairs,exclude=None):
    Ds=[]
    for j,(f,sx,sy) in enumerate(pairs):
        if j==exclude: continue
        for p in RAW.points:
            if abs(p.sx-sx)<1 and abs(p.sy-sy)<1:
                Ds.append(np.array(f[:2])-np.array(p.median_feat()[:2])); break
    return np.median(np.array(Ds),axis=0)

def model(D, merge_val_pairs=()):
    c=GazeCalibrator(W,H)
    for p in RAW.points:
        arr=np.array(p.samples,float); arr[:,0]+=D[0]; arr[:,1]+=D[1]
        c.points.append(CalPoint(p.sx,p.sy,[tuple(r) for r in arr]))
    for f,sx,sy in merge_val_pairs:
        c.points.append(CalPoint(sx,sy,[f]))
    c._rehydrate()
    return c

def gate_honest_LOO_shift(pairs):
    """Для точки i: сдвиг по8 другим, модель=только сдвинутый fit, эвал val_i."""
    errs=[];hits=0
    for i in range(9):
        c=model(D_med(pairs,exclude=i))
        pr=c.predict(*pairs[i][0]); sx,sy=pairs[i][1],pairs[i][2]
        errs.append(math.hypot(pr[0]-sx,pr[1]-sy)); hits+=box(pr,sx,sy)
    return np.array(errs),hits

def gate_insample_shift(pairs):
    """Сдвиг по всем9, эвал на тех же val (2 параметра на 9 точек)."""
    c=model(D_med(pairs))
    errs=[];hits=0
    for i in range(9):
        pr=c.predict(*pairs[i][0]); sx,sy=pairs[i][1],pairs[i][2]
        errs.append(math.hypot(pr[0]-sx,pr[1]-sy)); hits+=box(pr,sx,sy)
    return np.array(errs),hits

def usage_random(pairs, rng, merge, n=60):
    """Случайные позиции (прокси клавиш) с шумом фиксации."""
    D=D_med(pairs)
    c=model(D, pairs[:9]+pairs[9:] if merge else ())
    errs=[];hits=0
    for _ in range(n):
        sx=float(rng.uniform(0.1,0.9)*W); sy=float(rng.uniform(0.1,0.9)*H)
        q=feat_at(sx,sy)+np.array([*drift_of("run4",sx,sy,rng),0,0])+rng.normal(0,0.0015,4)
        pr=c.predict(*q)
        if pr is None: continue
        errs.append(math.hypot(pr[0]-sx,pr[1]-sy)); hits+=box(pr,sx,sy)
    return np.array(errs),hits,n

def usage_gridfresh(pairs,rng,merge,n=27):
    """Свежие фиксации в9 точках (то, что видит пользователь сразу после калибровки)."""
    D=D_med(pairs)
    c=model(D, pairs[:9]+pairs[9:] if merge else ())
    errs=[];hits=0
    for i in range(9):
        for _ in range(n//9):
            f=F[i]+np.array([*drift_of("run4",*GRID[i],rng),0,0])+rng.normal(0,0.0015,4)
            pr=c.predict(*f); sx,sy=GRID[i]
            errs.append(math.hypot(pr[0]-sx,pr[1]-sy)); hits+=box(pr,sx,sy)
    return np.array(errs),hits

print(f"{'сцен':<8} {'гейт честный LOO':^22} {'гейт ин-семпл':^22} | {'случ.поз без слияния':^22} {'случ.поз + слияние':^22} | {'свежая фикс fit-модель':^22} {'свежая фикс + слияние':^22}")
for kind in ["none","global","gradient","run4","wild"]:
    rng=np.random.default_rng(5)
    p=make_val(kind,rng)
    ge,gh=gate_honest_LOO_shift(p)
    ie,ih=gate_insample_shift(p)
    re,rh,rn=usage_random(p,rng,merge=False)
    me,mh,_=usage_random(p,rng,merge=True)
    fe,fh=usage_gridfresh(p,rng,merge=False)
    xe,xh=usage_gridfresh(p,rng,merge=True)
    def f(e,h,n): return f"{100*h/n:3.0f}% m={e.mean():5.1f} M={e.max():5.0f}"
    print(f"{kind:<8} {f(ge,gh,9):^22} {f(ie,ih,9):^22} | {f(re,rh,rn):^22} {f(me,mh,rn):^22} | {f(fe,fh,27):^22} {f(xe,xh,27):^22}")
