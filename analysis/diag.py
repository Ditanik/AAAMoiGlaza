import json, math
import numpy as np

d = json.load(open('/home/user/analysis/v2_run.json'))
W, H = d['screen']
pts = d['points']

def med(s):
    a = np.array(s)
    return np.median(a, axis=0)

anchors = []  # (sx, sy, h, v)
for p in pts:
    m = med(p['samples'])
    anchors.append((p['sx'], p['sy'], float(m[0]), float(m[1])))

A = np.array(anchors)
print("=== Fit-медианы (h, v) и размах внутри точки ===")
for p in pts:
    a = np.array(p['samples'])
    hh, vv = a[:,0], a[:,1]
    print(f"  sx={p['sx']:7.1f} sy={p['sy']:7.1f} | h={np.median(hh):.4f} v={np.median(vv):.4f} | in-point std h={hh.std():.4f} v={vv.std():.4f} (px: h={hh.std()*9530:.0f} v={vv.std()*17300:.0f})")

# локальные масштабы px per unit
hs, vs = A[:,2], A[:,3]
sxs, sys = A[:,0], A[:,1]
kh = np.polyfit(hs, sxs, 1)[0]; kv = np.polyfit(vs, sys, 1)[0]
print(f"\nМасштаб: 1 unit h = {kh:.0f} px, 1 unit v = {kv:.0f} px")

EPS2 = 4e-4
def idw_predict(feat, anchors, eps2=EPS2, dims=(0,1)):
    num = np.zeros(2); den = 0.0
    for (sx, sy, h, v) in anchors:
        dd = 0.0
        if 0 in dims: dd += (feat[0]-h)**2
        if 1 in dims: dd += (feat[1]-v)**2
        w = 1.0/(dd+eps2)**2
        num += w*np.array([sx, sy]); den += w
    return num/den

# 1) self-test: предсказание на самом якоре
print("\n===1. Self-test: модель на собственном якоре (ошибка = загрязнение eps) ===")
self_errs = []
for (sx, sy, h, v) in anchors:
    pr = idw_predict((h, v), anchors)
    e = math.hypot(pr[0]-sx, pr[1]-sy)
    self_errs.append(e)
    print(f"  ({sx:6.1f},{sy:6.1f}) -> pred=({pr[0]:6.1f},{pr[1]:6.1f})  err={e:6.1f} px")
print(f"  mean self-err = {np.mean(self_errs):.1f} px")

# 2) LOO по якорям
print("\n===2. LOO: предсказание точки без её якоря (качество интерполяции) ===")
loo_errs = []
for i, (sx, sy, h, v) in enumerate(anchors):
    others = anchors[:i]+anchors[i+1:]
    pr = idw_predict((h, v), others)
    e = math.hypot(pr[0]-sx, pr[1]-sy)
    loo_errs.append(e)
    print(f"  ({sx:6.1f},{sy:6.1f}) -> err={e:6.1f} px")
print(f"  mean LOO = {np.mean(loo_errs):.1f} px")

# 3) split-half: первые 13 сэмплов = pseudo-fit, последние 14 = pseudo-val
print("\n===3. Split-half (полупериоды внутри1.6 с): pseudo-fit vs pseudo-val ===")
sh_errs = []
pseudo_fit = []
for p in pts:
    a = np.array(p['samples'])
    mf = np.median(a[:13], axis=0); mv = np.median(a[13:], axis=0)
    pseudo_fit.append((p['sx'], p['sy'], float(mf[0]), float(mf[1])))
    # ошибка pseudo-val = |model_pseudofit(mv_features) - grid|
    pr = idw_predict((float(mv[0]), float(mv[1])), pseudo_fit)
    e = math.hypot(pr[0]-p['sx'], pr[1]-p['sy'])
    dv = float(mv[1]-mf[1]); dh = float(mv[0]-mf[0])
    sh_errs.append(e)
    print(f"  ({p['sx']:6.1f},{p['sy']:6.1f}) err={e:6.1f} px | dh={dh:+.4f} dv={dv:+.4f} (px: {dh*kh:+.0f},{dv*kv:+.0f})")
print(f"  mean split-half = {np.mean(sh_errs):.1f} px  (прогон4 fit->val =147 px)")

# 4) reported val errors из файла
rep = d['stats']['loo_errs']
print(f"\n===4. Ошибки прогона4 (из отчёта): {[round(x) for x in rep]} mean={np.mean(rep):.0f}")
print(f"  self-test mean={np.mean(self_errs):.0f} | LOO mean={np.mean(loo_errs):.0f} | split-half mean={np.mean(sh_errs):.0f}")
print(f"  => вклад дрейфа fit->val ≈ {np.mean(rep)-np.mean(self_errs):.0f} px (report - self)")

# 5) варианты eps2 на LOO и self
print("\n===5. Варианты eps2: self / LOO (mean px) ===")
for eps2 in [1e-8, 1e-6, 1e-5, 1e-4, 4e-4, 1e-3, 4e-3]:
    se = np.mean([math.hypot(*(idw_predict((h,v),anchors,eps2)-np.array([sx,sy]))) for sx,sy,h,v in anchors])
    le = np.mean([math.hypot(*(idw_predict((h,v),anchors[:i]+anchors[i+1:],eps2)-np.array([sx,sy]))) for i,(sx,sy,h,v) in enumerate(anchors)])
    print(f"  eps2={eps2:<8g} self={se:7.1f}  LOO={le:7.1f}")

# 6) варианты размерности
print("\n===6. Размерность (eps2=1e-6): self / LOO ===")
for dims, name in [((0,1),'2D h,v'), ((0,1,2,3),'4D h,v,nh,nv')]:
    se = np.mean([math.hypot(*(idw_predict((h,v),anchors,1e-6,dims)-np.array([sx,sy]))) for sx,sy,h,v in anchors])
    le = np.mean([math.hypot(*(idw_predict((h,v),anchors[:i]+anchors[i+1:],1e-6,dims)-np.array([sx,sy]))) for i,(sx,sy,h,v) in enumerate(anchors)])
    print(f"  {name}: self={se:7.1f}  LOO={le:7.1f}")

# 7) split-half с лучшими вариантами
print("\n===7. Split-half для вариантов eps2 (2D) ===")
pf = pseudo_fit
for eps2 in [1e-8, 1e-6, 4e-4]:
    errs = []
    for p in pts:
        a = np.array(p['samples']); mv = np.median(a[13:], axis=0)
        pr = idw_predict((float(mv[0]),float(mv[1])), pf, eps2)
        errs.append(math.hypot(pr[0]-p['sx'], pr[1]-p['sy']))
    print(f"  eps2={eps2:<8g} split-half mean={np.mean(errs):7.1f} max={np.max(errs):7.1f}")
