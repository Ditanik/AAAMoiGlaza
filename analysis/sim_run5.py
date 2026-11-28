"""Симуляция поведения predict() по реальным якорям run5 (v2_run.json).

Цель: подтвердить/опровергнуть гипотезу «курсор прилипает к центру (1280,720)
из-за p=2 (почти nearest-neighbor) при разреженной 3×3 сетке якорей и
неактивных nh/nv». А также оценить, как меняется поведение при p=1.
"""
import json
import numpy as np

D = json.load(open("/home/user/analysis/v2_run.json"))
SCREEN = D["screen"]                      # [2560, 1440]
pts = D["points"]
feats = np.asarray([np.median(np.asarray(p["samples"], float), 0) for p in pts])
targets = np.asarray([[p["sx"], p["sy"]] for p in pts])
STD = feats.std(0)
ACTIVE = STD > 0.005
ACTIVE[0] = ACTIVE[1] = True
SCALE = np.where(ACTIVE, np.maximum(STD, 0.01), 1.0)
EPS2 = 4e-4

print("Экран:", SCREEN)
print("Якоря (sx,sy):")
for i, (t, f) in enumerate(zip(targets, feats)):
    print(f"  #{i}  экран=({t[0]:.0f},{t[1]:.0f})  feat=({f[0]:.3f},{f[1]:.3f},{f[2]:.3f},{f[3]:.3f})")
print("feat std:", np.round(STD, 4))
print("active  :", ACTIVE, " scale:", np.round(SCALE, 4))


def predict(query, p):
    q = np.asarray(query, float)
    delta = feats - q
    delta[:, ~ACTIVE] = 0.0
    d2 = np.sum((delta / SCALE) ** 2, axis=1)
    if p == 2:
        w = 1.0 / (d2 + EPS2) ** 2
    else:  # p == 1  -> w = 1/(d2+eps)
        w = 1.0 / (d2 + EPS2)
    xy = (w[:, None] * targets).sum(0) / w.sum()
    return np.clip(xy, 0, np.asarray(SCREEN) - 1)


# --- Аппроксимация обратного отображения экран->признаки (аффинная LS) ---
# Признак как линейная ф-я от экрана:  feat ≈ M @ [x, y, 1].
B = np.hstack([targets, np.ones((len(targets), 1))])   # (9,3)
M = np.linalg.pinv(B) @ feats                          # (3,4)
def screen_to_feat(x, y):
    return M[0] * x + M[1] * y + M[2]                   # (4,) признак

# --- Клавиатура: горизонтальная полоса, занимает почти всю ширину. ---
# Вертикальное положение неизвестно точно -> проверим несколько вариантов.
def keyboard_points(y_center, half_h=180, x_margin=120, n=13):
    xs = np.linspace(x_margin, SCREEN[0] - x_margin, n)
    return [(x, y_center) for x in xs]

def evaluate(y_center, p):
    kp = keyboard_points(y_center)
    preds = np.asarray([predict(screen_to_feat(x, y), p) for (x, y) in kp])
    # к какому якорю ближе всего каждое предсказание
    nearest = [int(np.argmin(np.hypot(targets[:, 0] - px, targets[:, 1] - py)))
               for (px, py) in preds]
    spread = preds.std(0)
    return preds, nearest, spread

print("\n=== СИМУЛЯЦИЯ: взгляд бежит по клавишам одного ряда ===")
for yc in (200, 480, 720, 960, 1200):
    for p in (2, 1):
        preds, nearest, spread = evaluate(yc, p)
        # доля предсказаний, попавших в центральный якорь #0 (1280,720)
        cx, cy = targets[0]
        hit_center = sum(1 for (px, py) in preds
                         if abs(px - cx) < 60 and abs(py - cy) < 60)
        print(f"  ряд y={yc:4d}  p={p}  разброс(X,Y)=({spread[0]:5.1f},{spread[1]:5.1f})px  "
              f"->центру={hit_center}/{len(preds)}  якоря={nearest}")
