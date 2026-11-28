"""Кандидат-фикс в рамках ТЗ (9 якорей): гладкая глобальная модель вместо
IDW p=2. Проверяем полином 2-й степени feature->экран (6 параметров на ось,
9 точек -> 3 степени свободы), обученный МНК на тех же 9 якорях run5.

Меряем:
 - LOO-точность по ТЗ (допуск ±179 x ±101 px) -> всё ещё >=85%?
 - разрешение клавиатуры: исчезает ли «прилипание к центру»?
"""
import json
import numpy as np

D = json.load(open("/home/user/analysis/v2_run.json"))
SW, SH = D["screen"]
TOL = (0.07 * SW, 0.07 * SH)
pts = D["points"]
feats = np.asarray([np.median(np.asarray(p["samples"], float), 0) for p in pts])
targ = np.asarray([[p["sx"], p["sy"]] for p in pts])
EPS2 = 4e-4

# обучение полинома степени 2: [1, h, v, h*v, h^2, v^2]
def poly_basis(f):
    h, v = f[0], f[1]
    return np.array([1, h, v, h * v, h * h, v * v])

PHI = np.asarray([poly_basis(f) for f in feats])      # (9,6)
COEF = np.linalg.lstsq(PHI, targ, rcond=None)[0]       # (6,2)

def predict_poly(f):
    return np.clip(PHI[0] * 0 + (np.asarray([poly_basis(f)]) @ COEF)[0],
                   0, np.array([SW - 1, SH - 1]))

# аффинная обратная map экран->признак (для «взгляда в клавишу»)
B = np.hstack([targ, np.ones((len(targ), 1))])
M = np.linalg.pinv(B) @ feats
feat_of = lambda xy: M[0] * xy[0] + M[1] * xy[1] + M[2]

# --- LOO по ТЗ на полиноме ---
errs = []
hits = 0
for i in range(len(feats)):
    phii = np.delete(PHI, i, 0); ti = np.delete(targ, i, 0)
    ci = np.linalg.lstsq(phii, ti, rcond=None)[0]
    pred = (poly_basis(feats[i]) @ ci)
    dx = abs(pred[0] - targ[i, 0]); dy = abs(pred[1] - targ[i, 1])
    errs.append(float(np.hypot(dx, dy)))
    if dx <= TOL[0] and dy <= TOL[1]:
        hits += 1
print("=== Полином 2-й степени, LOO по ТЗ (допуск ±%.0f x ±%.0f px) ===" % TOL)
print(f"  попаданий: {hits}/{len(feats)} = {100*hits/len(feats):.0f}%   "
      f"сред/макс ошибка = {np.mean(errs):.1f} / {np.max(errs):.1f} px")

# --- разрешение клавиатуры ---
cen = targ[0]
def keyboard_rows(ycs, n=15, xm=140):
    return {yc: [(x, yc) for x in np.linspace(xm, SW - xm, n)] for yc in ycs}

print("\n=== Разрешение клавиатуры: куда попадает курсор при взгляде по ряду ===")
ycs = (200, 480, 720, 960, 1200)
rows = keyboard_rows(ycs)
for yc in ycs:
    preds = [predict_poly(feat_of(xy)) for xy in rows[yc]]
    nearest = [int(np.argmin(np.hypot(targ[:, 0] - p[0], targ[:, 1] - p[1]))) for p in preds]
    hit_c = sum(1 for p in preds if abs(p[0]-cen[0]) < 80 and abs(p[1]-cen[1]) < 80)
    distinct = len(set((round(p[0]), round(p[1])) for p in preds))
    print(f"  ряд y={yc:4d}: якоря/ближ.точки={nearest}  ->центру={hit_c}/{len(preds)}  "
          f"различных позиций курсора={distinct}")

# сравнение: то же с базовым IDW p=2 (исходный баг)
def predict_idw(query, p):
    std = feats.std(0); act = std > 0.005; act[0] = act[1] = True
    scale = np.where(act, np.maximum(std, 0.01), 1.0)
    q = np.asarray(query, float); delta = feats - q; delta[:, ~act] = 0.0
    d2 = np.sum((delta/scale)**2, axis=1)
    w = 1.0/(d2+EPS2)**2 if p == 2 else 1.0/(d2+EPS2)
    return np.clip((w[:, None]*targ).sum(0)/w.sum(), 0, np.array([SW-1, SH-1]))

print("\n=== Тот же ряд, исходный IDW p=2 (для сравнения) ===")
for yc in ycs:
    preds = [predict_idw(feat_of(xy), 2) for xy in rows[yc]]
    nearest = [int(np.argmin(np.hypot(targ[:,0]-p[0], targ[:,1]-p[1]))) for p in preds]
    hit_c = sum(1 for p in preds if abs(p[0]-cen[0])<80 and abs(p[1]-cen[1])<80)
    distinct = len(set((round(p[0]),round(p[1])) for p in preds))
    print(f"  ряд y={yc:4d}: ->центру={hit_c}/{len(preds)}  различных позиций курсора={distinct}")
