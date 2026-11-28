"""Полная сквозная симуляция поведения курсора на РЕАЛЬНОЙ геометрии клавиатуры.

Для каждой реальной клавиши:
  - берём центр клавиши (cx,cy) на экране 2560x1440;
  - находим признаки взгляда (аффинная обратная map экран->признак);
  - predict(p) -> куда попадёт курсор;
  - проверяем, на какую клавишу (если вообще) он попал (аналог key_at).

Сравниваем p=2 (исходный баг) и p=1.
"""
import os, sys, json
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, "/home/user/aaaglaza")
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QPoint
from keyboard_widget import KeyboardWidget
import numpy as np

# ---- модель из run5 (v2_run.json) ----
D = json.load(open("/home/user/analysis/v2_run.json"))
SW, SH = D["screen"]
feats = np.asarray([np.median(np.asarray(p["samples"], float), 0) for p in D["points"]])
targ = np.asarray([[p["sx"], p["sy"]] for p in D["points"]])
EPS2 = 4e-4

def build(feats, targets):
    std = feats.std(0); act = std > 0.005; act[0] = act[1] = True
    scale = np.where(act, np.maximum(std, 0.01), 1.0)
    return feats, targets, act, scale

def predict(q, model, p):
    feats, targets, act, scale = model
    q = np.asarray(q, float); d = feats - q; d[:, ~act] = 0.0
    d2 = np.sum((d/scale)**2, axis=1)
    w = 1.0/(d2+EPS2)**2 if p == 2 else 1.0/(d2+EPS2)
    return np.clip((w[:, None]*targets).sum(0)/w.sum(), 0, np.array([SW-1, SH-1]))

model = build(feats, targ)
# аффинная обратная map
Bm = np.hstack([targ, np.ones((len(targ), 1))])
M = np.linalg.pinv(Bm) @ feats
feat_of = lambda xy: M[0]*xy[0] + M[1]*xy[1] + M[2]

# ---- реальная геометрия клавиатуры ----
app = QApplication(sys.argv)
kbd = KeyboardWidget(); kbd.setGeometry(0, 0, SW, SH); kbd.show(); app.processEvents()
keys = []
for b in kbd.keys:
    g = b.geometry()
    keys.append((b.key_id, g.x(), g.y(), g.width(), g.height()))
print(f"Всего клавиш: {len(keys)}")

def key_at_point(px, py):
    for (kid, x, y, w, h) in keys:
        if x <= px < x + w and y <= py < y + h:
            return kid
    return None

def run(p):
    correct = on_other = on_gap = 0
    examples = []
    for (kid, x, y, w, h) in keys:
        cx, cy = x + w/2, y + h/2
        pred = predict(feat_of((cx, cy)), model, p)
        hit = key_at_point(pred[0], pred[1])
        if hit == kid:
            correct += 1
        elif hit is None:
            on_gap += 1
        else:
            on_other += 1
        if len(examples) < 6 or (kid in ("ch:р", "ch:т", "ch:ф", "ch:э", "ch: ", "enter") ):
            examples.append((kid, (round(cx), round(cy)), (round(pred[0]), round(pred[1])), hit))
    return correct, on_other, on_gap, examples

for p in (2, 1):
    c, o, g, ex = run(p)
    print(f"\n=== p={p} ===")
    print(f"  клавиш всего={len(keys)}  попал в СВОЮ клавишу={c} ({100*c/len(keys):.0f}%)  "
          f"в ДРУГУЮ={o}  в ПУСТОТУ(промах)={g}")
    print("  примеры (клавиша -> центр -> предсказание -> куда попал):")
    for kid, ctr, pr, hit in ex:
        print(f"    {kid:8s} центр={ctr}  курсор={pr}  -> {hit}")

# куда попадает «нейтральный» взгляд в центр и в 4 квадранта
print("\n=== Куда смотрится в опорные точки (центр/углы клавиатуры) ===")
for (name, xy) in [("центр(1280,720)", (1280,720)),
                   ("лево-верх(400,300)", (400,300)),
                   ("право-верх(2160,300)",(2160,300)),
                   ("лево-низ(400,1100)", (400,1100)),
                   ("право-низ(2160,1100)",(2160,1100))]:
    pr = predict(feat_of(xy), model, 2)
    print(f"  смотрим {name}: курсор={tuple(round(v) for v in pr)}  на клавише={key_at_point(*pr)}")
