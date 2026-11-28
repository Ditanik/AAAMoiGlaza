import json, math
import numpy as np

d = json.load(open('/home/user/analysis/v2_run.json'))
W, H = d['screen']
pts = d['points']
report = d['stats']['loo_errs']  # magnitudes per grid point (run used eps2=4e-4)

anchors = []
for p in pts:
    m = np.median(np.array(p['samples']), axis=0)
    anchors.append([p['sx'], p['sy'], float(m[0]), float(m[1])])

EPS2 = 4e-4  # модель прогона4
def idw(feat, eps2=EPS2):
    num = np.zeros(2); den = 0.0
    for sx, sy, h, v in anchors:
        dd = (feat[0]-h)**2 + (feat[1]-v)**2
        w = 1.0/(dd+eps2)**2
        num += w*np.array([sx, sy]); den += w
    return num/den

# pollution vector pol_i = IDW(F_i) - P_i  (известен)
# report  e_i = |pol_i + J_i @ Delta|  (гипотеза глобального дрейфа Delta=(dh,dv))
pol = []; J = []; F = []
for i,(sx,sy,h,v) in enumerate(anchors):
    pred = idw((h,v))
    pol.append(pred - np.array([sx,sy]))
    F.append((h,v))
    # Якобиан численно
    Jm = np.zeros((2,2))
    for k,eps in enumerate([1e-5,1e-5]):
        dp = [h,v]; dp[k]+=eps
        dm = [h,v]; dm[k]-=eps
        Jm[:,k] = (idw(dp)-idw(dm))/(2*eps)
    J.append(Jm)
pol = np.array(pol); report = np.array(report)

def resid(delta):
    return np.array([np.linalg.norm(pol[i] + J[i]@delta) - report[i] for i in range(9)])

# коarse grid + локальный спуск
best = None
for dh in np.linspace(-0.05,0.05,41):
    for dv in np.linspace(-0.05,0.05,41):
        r = resid(np.array([dh,dv])); s = np.sum(r**2)
        if best is None or s < best[0]: best = (s,dh,dv)
s,dh,dv = best
# refine
from scipy.optimize import minimize
res = minimize(lambda x: np.sum(resid(x)**2), [dh,dv], method='Nelder-Mead')
dh,dv = res.x; r = resid(res.x)
print(f"Глобальный дрейф: dh={dh:+.5f} dv={dv:+.5f} (px: {dh*9429:+.0f}, {dv*19895:+.0f})")
print(f"Residual rms = {np.sqrt(np.mean(r**2)):.1f} px (это НЕобъяснённая часть)")
print("per-point: e_i (отчёт) vs |pol+J D| (модель):")
for i,p in enumerate(pts):
    m = np.linalg.norm(pol[i] + J[i]@res.x)
    print(f"  ({p['sx']:6.1f},{p['sy']:6.1f}) отчёт={report[i]:5.1f}  fit={m:5.1f}  resid={r[i]:+6.1f}  pol=({pol[i][0]:+6.1f},{pol[i][1]:+6.1f})")

# сравнение: сколько объясняет один только eps-поллюция (D=0)?
r0 = np.array([np.linalg.norm(pol[i]) - report[i] for i in range(9)])
print(f"\nD=0 (только поллюция): rms residual = {np.sqrt(np.mean(r0**2)):.1f} px")
print(f"глобальный D:          rms residual = {np.sqrt(np.mean(r**2)):.1f} px")

# сколько ОЖИДАЕМЫХ ошибок после коррекции глобальным D (прогноз):
# после коррекции (сдвиг якорей на +D в feature-space) ошибка на val = |pol_i + J_i D - J_i D|... 
# коррекция: pred(V)=IDW_D(F+D)~P+pol+J D ; хотим сравнить с P : ошибка = |pol + J D|... = то же что fit.
# Нет: после коррекции модель строится на якорях со сдвинутыми фичами F+D, предсказание на V=F+D:
# IDW_{F+D}(F+D) = то же что IDW_F(F) = P + pol. Ошибка = |pol|.
print(f"\nПрогноз после коррекции глобальным D: ошибка = |pol| -> mean={np.mean(np.linalg.norm(pol,axis=1)):.1f} px, "
      f"max={np.max(np.linalg.norm(pol,axis=1)):.1f} px")
# а если eps2 -> 1e-6 вместе с коррекцией: pol -> 0, ошибка -> остаточный пер-поинт дрейф
