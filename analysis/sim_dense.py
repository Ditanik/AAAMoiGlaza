"""Подбор плотности сетки калибровки при p=1.5.

Для каждого варианта сетки (cols x rows):
  - генерируем экранные позиции якорей (с отступами);
  - оцениваем признаки взгляда в них через линейную map экрана->признак,
    обученную на реальных 9 якорях run5 (наилучшая линейная оценка);
  - строим модель IDW и измеряем:
      * долю из 57 клавиш, куда курсор попадает ТОЧНО в эту клавишу (hit%);
      * LOO-гейт ТЗ (допуск ±179 x ±101 px) — сколько якорей попадает.
Цель: найти сетку ~20 якорей, дающую hit% >= ~85% и прохождение гейта.
"""
import os, sys, json
import numpy as np

D = json.load(open("/home/user/analysis/v2_run.json"))
SW, SH = D["screen"]
TOL = (0.07*SW, 0.07*SH)
feats = np.asarray([np.median(np.asarray(p["samples"], float), 0) for p in D["points"]])
targ = np.asarray([[p["sx"], p["sy"]] for p in D["points"]])
EPS2 = 4e-4

# линейная map экрана->признак (наилучшая оценка для новых позиций)
B = np.hstack([targ, np.ones((len(targ), 1))])
M = np.linalg.pinv(B) @ feats
feat_of = lambda xy: M[0]*xy[0] + M[1]*xy[1] + M[2]

# геометрия клавиатуры (реконструирована из раскладки + замера)
keys = [(k["key"], k["x"], k["y"], k["w"], k["h"])
        for k in json.load(open("/home/user/analysis/kbd_geom.json"))]

def key_at_point(px, py):
    for (kid, x, y, w, h) in keys:
        if x <= px < x+w and y <= py < y+h:
            return kid
    return None

def make_model(anch_xy, p):
    F = np.asarray([feat_of(xy) for xy in anch_xy])
    T = np.asarray(anch_xy, float)
    std = F.std(0); act = std > 0.005; act[0] = act[1] = True
    scale = np.where(act, np.maximum(std, 0.01), 1.0)
    return F, T, act, scale

def predict(q, model, p):
    F, T, act, scale = model
    q = np.asarray(q, float); d = F-q; d[:, ~act] = 0.0
    d2 = np.sum((d/scale)**2, axis=1)
    w = 1.0/(d2+EPS2)**p
    return np.clip((w[:, None]*T).sum(0)/w.sum(), 0, np.array([SW-1, SH-1]))

def eval_grid(cols, rows, mx, my, p):
    xs = np.linspace(mx, 1-mx, cols)
    ys = np.linspace(my, 1-my, rows)
    anch = [(xs[c]*SW, ys[r]*SH) for r in range(rows) for c in range(cols)]
    model = make_model(anch, p)
    hits = 0
    for (kid, x, y, w, h) in keys:
        cx, cy = x+w/2, y+h/2
        pred = predict(feat_of((cx, cy)), model, p)
        if key_at_point(*pred) == kid:
            hits += 1
    hit = 100*hits/len(keys)
    # LOO гейт
    F, T, act, scale = model
    ok = 0
    for i in range(len(F)):
        mask = np.ones(len(F), bool); mask[i] = False
        m2 = (F[mask], T[mask], act, scale)
        pr = predict(F[i], m2, p)
        if abs(pr[0]-T[i,0]) <= TOL[0] and abs(pr[1]-T[i,1]) <= TOL[1]:
            ok += 1
    gate = 100*ok/len(F)
    return len(anch), hit, gate

print(f"Клавиш: {len(keys)}  ТЗ-допуск: ±{TOL[0]:.0f}x±{TOL[1]:.0f} px")
print(f"{'сетка':>10s} {'якорей':>7s} {'hit%':>7s} {'гейт%':>7s}")
for (c, r) in [(3,3),(4,3),(5,4),(6,4),(5,5),(6,5),(7,5),(8,5)]:
    n, hit, gate = eval_grid(c, r, 0.10, 0.10, 1.5)
    print(f"  {c}x{r:>2d}     {n:>4d}    {hit:6.1f}  {gate:6.1f}")

# базовый run5 (9, p=2) для сравнения
base = make_model([(t[0],t[1]) for t in targ], 2)
hits = 0
for (kid, x, y, w, h) in keys:
    cx, cy = x+w/2, y+h/2
    if key_at_point(*predict(feat_of((cx,cy)), base, 2)) == kid: hits += 1
print(f"  БАЗА 9x(p2):  9    {100*hits/len(keys):6.1f}   (исходный баг)")
