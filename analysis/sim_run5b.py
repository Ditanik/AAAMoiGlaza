"""Углублённая диагностика + проверка кандидатов на фикс.

Базовая модель — реальные 9 якорей run5 (v2_run.json).
Проверяем:
 1) Точность аппроксимации экран->признаки (аффинная).
 2) Прямое поле выхода predict по сетке признаков: ширина «бассейна» центра.
 3) Кандидаты на фикс:
    A) p=1 вместо p=2  (только смена степени)
    B) добавить внутренние якоря (плотнее сетка)
    C) A + B
Для каждого — доля клавиш ряда, попадающих в центр, и разброс курсора.
"""
import json
import numpy as np

D = json.load(open("/home/user/analysis/v2_run.json"))
SCREEN = np.asarray(D["screen"])
pts = D["points"]
feats0 = np.asarray([np.median(np.asarray(p["samples"], float), 0) for p in pts])
targ0 = np.asarray([[p["sx"], p["sy"]] for p in pts])
STD0 = feats0.std(0)
ACT0 = STD0 > 0.005
ACT0[0] = ACT0[1] = True
SCALE0 = np.where(ACT0, np.maximum(STD0, 0.01), 1.0)
EPS2 = 4e-4

# 1) Аффинная аппроксимация экран->признаки (для генерации синтетики и обратного пути)
B = np.hstack([targ0, np.ones((len(targ0), 1))])     # (9,3)
M = np.linalg.pinv(B) @ feats0                        # (3,4)  feat = M@[x,y,1]
feat_of = lambda xy: M[0] * xy[0] + M[1] * xy[1] + M[2]
resid = np.linalg.norm(feats0 - np.asarray([feat_of(t) for t in targ0]), axis=1)
print("Аффинная аппрокс экран->признаки: остаток по 9 якорям (сред/макс) = "
      f"{resid.mean():.4f} / {resid.max():.4f}  (в масштабе признаков ~0.08)")

def make_model(feats, targets):
    std = feats.std(0)
    act = std > 0.005
    act[0] = act[1] = True
    scale = np.where(act, np.maximum(std, 0.01), 1.0)
    return feats, targets, act, scale

def predict(query, feats, targets, act, scale, p):
    q = np.asarray(query, float)
    delta = feats - q
    delta[:, ~act] = 0.0
    d2 = np.sum((delta / scale) ** 2, axis=1)
    w = 1.0 / (d2 + EPS2) ** 2 if p == 2 else 1.0 / (d2 + EPS2)
    xy = (w[:, None] * targets).sum(0) / w.sum()
    return np.clip(xy, 0, SCREEN - 1)

base = make_model(feats0, targ0)

# 2) Прямое поле выхода по сетке признаков (h x v); где бассейн центра?
cen = targ0[0]  # 1280,720
print("\n=== Поле выхода predict(p=2) по сетке признаков ===")
hs = np.linspace(0.40, 0.64, 25)
vs = np.linspace(0.43, 0.50, 15)
out = np.zeros((len(vs), len(hs), 2))
for i, v in enumerate(vs):
    for j, h in enumerate(hs):
        out[i, j] = predict([h, v, 0.47, 0.44], *base, 2)
# доля ячеек, чьё предсказание в пределах 80px от центра
near = np.sum(np.hypot(out[..., 0] - cen[0], out[..., 1] - cen[1]) < 80)
print(f"  доля сетки признаков, дающая курсор в 80px от центра: "
      f"{100*near/out[...,0].size:.0f}%  (центральный «мёртвый» бассейн)")

# 3) Кандидаты на фикс
def keyboard_row(yc, x_margin=140, n=15):
    return [(x, yc) for x in np.linspace(x_margin, SCREEN[0] - x_margin, n)]

def assess(model, p, ycs=(200, 480, 720, 960, 1200)):
    hit_c = 0; tot = 0; spreads = []
    for yc in ycs:
        for (x, y) in keyboard_row(yc):
            pred = predict(feat_of((x, y)), *model, p)
            if abs(pred[0]-cen[0]) < 80 and abs(pred[1]-cen[1]) < 80:
                hit_c += 1
            tot += 1
        ks = [predict(feat_of(xy), *model, p) for xy in keyboard_row(yc)]
        ks = np.asarray(ks)
        spreads.append(ks.std(0).mean())
    return hit_c, tot, np.mean(spreads)

print("\n=== Оценка по рядам клавиатуры (5 рядов x 15 клавиш) ===")
hc, tot, sp = assess(base, 2); print(f"  база p=2            : ->центру {hc}/{tot} ({100*hc/tot:.0f}%)  средн.разброс {sp:.0f}px")
hc, tot, sp = assess(base, 1); print(f"  база p=1            : ->центру {hc}/{tot} ({100*hc/tot:.0f}%)  средн.разброс {sp:.0f}px")

# Кандидат B: плотная сетка якорей 5x4 (20 точек) через аффинную map признаков
gx = np.linspace(200, 2360, 5)
gy = np.linspace(150, 1290, 4)
grid_xy = [(x, y) for y in gy for x in gx]
gf = np.asarray([feat_of(xy) for xy in grid_xy])
gt = np.asarray(grid_xy, float)
dens = make_model(gf, gt)
hc, tot, sp = assess(dens, 2); print(f"  плотные якоря 5x4 p=2: ->центру {hc}/{tot} ({100*hc/tot:.0f}%)  средн.разброс {sp:.0f}px")
hc, tot, sp = assess(dens, 1); print(f"  плотные якоря 5x4 p=1: ->центру {hc}/{tot} ({100*hc/tot:.0f}%)  средн.разброс {sp:.0f}px")

# Кандидат C: ещё плотнее 7x5 (35)
gx = np.linspace(160, 2400, 7)
gy = np.linspace(130, 1310, 5)
grid_xy = [(x, y) for y in gy for x in gx]
gf = np.asarray([feat_of(xy) for xy in grid_xy]); gt = np.asarray(grid_xy, float)
dens2 = make_model(gf, gt)
hc, tot, sp = assess(dens2, 2); print(f"  плотные якоря 7x5 p=2: ->центру {hc}/{tot} ({100*hc/tot:.0f}%)  средн.разброс {sp:.0f}px")

# Бонус: база, но клавиатура сдвинута в НИЖНЮЮ треть (y 950..1250)
def assess_low(model, p):
    hit_c = 0; tot = 0
    for yc in (980, 1080, 1180):
        for xy in keyboard_row(yc):
            pred = predict(feat_of(xy), *model, p)
            if abs(pred[0]-cen[0]) < 80 and abs(pred[1]-cen[1]) < 80: hit_c += 1
            tot += 1
    return hit_c, tot
hc, tot = assess_low(base, 2); print(f"\n  база p=2, клавиатура внизу: ->центру {hc}/{tot} ({100*hc/tot:.0f}%)")
