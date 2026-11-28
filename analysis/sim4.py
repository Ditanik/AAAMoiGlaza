"""Сравнение кандидатов гейта на сценариях дрейфа, откалиброванных под прогон4."""
import sys, json, math, copy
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

def drift_of(kind, sx, sy, rng):
    if kind=="none":     return np.zeros(2)
    if kind=="global":   return np.array([-0.0286,-0.0044])
    if kind=="gradient": return np.array([-0.035+0.014*(sx/W), -0.008+0.005*(sy/H)])
    if kind=="run4":     # глобальный + пер-поинт остаток ~ rms87px (как форензика)
        return np.array([-0.0286+rng.normal(0,0.008), -0.0044+rng.normal(0,0.0035)])
    if kind=="wild":     # стресс: пер-поинт дрейф уровня худших ошибок прогона4
        return np.array([rng.normal(0,0.016), rng.normal(0,0.007)])
    raise ValueError(kind)

def make_val(kind, rng, noise=0.0006):
    out=[]
    for i,(sx,sy) in enumerate(GRID):
        f=F[i]+np.array([*drift_of(kind,sx,sy,rng),0,0])+rng.normal(0,noise,4)
        out.append((tuple(f),sx,sy))
    for sx,sy in QUART:
        f=feat_at(sx,sy)+np.array([*drift_of(kind,sx,sy,rng),0,0])+rng.normal(0,noise,4)
        out.append((tuple(f),sx,sy))
    return out

def drift_median(pairs, exclude=None):
    Ds=[]
    for j,(f,sx,sy) in enumerate(pairs):
        if j==exclude: continue
        for p in RAW.points:
            if abs(p.sx-sx)<1 and abs(p.sy-sy)<1:
                Ds.append(np.array(f[:2])-np.array(p.median_feat()[:2])); break
    return np.median(np.array(Ds),axis=0)

def shifted_cal(D, extra_points=()):
    c = GazeCalibrator(W,H)
    for p in RAW.points:
        arr=np.array(p.samples,float); arr[:,0]+=D[0]; arr[:,1]+=D[1]
        c.points.append(CalPoint(p.sx,p.sy,[tuple(r) for r in arr]))
    for p in extra_points:
        c.points.append(CalPoint(p.sx,p.sy,list(p.samples)))
    c._rehydrate()
    return c

def gate_shiftmergeCV(pairs, power=1):
    """Честный CV: сдвиг по8 точкам + слитая модель (fit+D_i, val_-i), эвал на val_i."""
    errs=[]; hits=0
    val_pts=[CalPoint(sx,sy,[med]) for med,sx,sy in pairs]
    for i in range(9):
        D=drift_median(pairs, exclude=i)
        extra=[vp for j,vp in enumerate(val_pts) if j!=i and j>=9]  # только четверти? нет — только сеточные не-i
        extra=[vp for j,vp in enumerate(val_pts[:9]) if j!=i]
        c=shifted_cal(D, extra)
        if power!=1:
            c2=GazeCalibrator(W,H); c2.points=c.points; c2._feats=c._feats
            # проще: используем сырой _idw с power — переопределим
            feats=np.asarray([p.median_feat() for p in c.points]); tg=np.asarray([[p.sx,p.sy] for p in c.points])
            std=feats.std(0); act=std>0.005; act[0]=act[1]=True
            sc=np.where(act,np.maximum(std,0.01),1.0)
            def idw(q):
                delta=feats-q; delta[:,~act]=0
                dd=np.sum((delta/sc)**2,1); w=1.0/(dd+0.0004)**power
                xy=(w[:,None]*tg).sum(0)/w.sum(); return float(xy[0]),float(xy[1])
            pr=idw(np.asarray(pairs[i][0]))
        else:
            pr=c.predict(*pairs[i][0])
        sx,sy=pairs[i][1],pairs[i][2]
        e=math.hypot(pr[0]-sx,pr[1]-sy); errs.append(e)
        if box(pr,sx,sy): hits+=1
    return np.array(errs),hits

def gate_shiftLOO(pairs):
    """Честный LOO сдвига: модель=fit+D_-i (без слития), эвал val_i."""
    errs=[];hits=0
    for i in range(9):
        D=drift_median(pairs, exclude=i)
        c=shifted_cal(D)
        pr=c.predict(*pairs[i][0]); sx,sy=pairs[i][1],pairs[i][2]
        e=math.hypot(pr[0]-sx,pr[1]-sy); errs.append(e)
        if box(pr,sx,sy): hits+=1
    return np.array(errs),hits

def deployed_usage(pairs, rng, n=3):
    """Прокси использования: слитая развёрнутая модель, свежие фиксации с шумом."""
    D=drift_median(pairs)
    val_pts=[CalPoint(sx,sy,[med]) for med,sx,sy in pairs]
    c=shifted_cal(D, val_pts)
    errs=[];hits=0
    for i in range(9):
        for _ in range(n):
            q=np.asarray(pairs[i][0])+rng.normal(0,0.0015,4)
            pr=c.predict(*q); sx,sy=pairs[i][1],pairs[i][2]
            e=math.hypot(pr[0]-sx,pr[1]-sy); errs.append(e)
            if box(pr,sx,sy): hits+=1
    return np.array(errs),hits

print(f"{'сцен':<9} {'метрика':<26} {'p=1':^26} {'p=2':^26}")
for kind in ["none","global","gradient","run4","wild"]:
    rng=np.random.default_rng(21)
    rows=[]
    for power in (1,2):
        g1e,g1h = gate_shiftLOO(make_val(kind,rng)) if power==1 else (None,None)
        g2e,g2h = gate_shiftmergeCV(make_val(kind,rng), power)
        ue,uh = deployed_usage(make_val(kind,rng), rng)
        rows.append((g1e,g1h,g2e,g2h,ue,uh))
    # none/для p=1 shiftLOO есть; для p=2 считаем отдельно shiftLOO с power через gate_shiftmergeCV без слития — упростим: показываем что есть
    r1,r2=rows
    def fmt(e,h,n): return f"{100*h/n:3.0f}% m={e.mean():5.1f}" if e is not None else "—"
    print(f"{kind:<9} {'гейт shift-LOO':<26} {fmt(r1[0],r1[1],9):<26} {'—':^26}")
    print(f"{'':<9} {'гейт shift+mergeCV':<26} {fmt(r1[2],r1[3],9):<26} {fmt(r2[2],r2[3],9):<26}")
    print(f"{'':<9} {'использование (слитая)':<26} {fmt(r1[4],r1[5],27):<26} {fmt(r2[4],r2[5],27):<26}")
    print()
