"""Аналитическая реконструкция геометрии клавиатуры (без PyQt6).

Раскладка взята из keyboard_widget.py (_build), а размеры строк/шаги — из
замера рендера (measure_kbd.py прошлого прогона):
  service y=124 h=115  | row1 y=247 h=230 | row2 y=485 h=231
  row3 y=724 h=231    | digits y=963 h=230 | bottom y=1201 h=231
Ширины/шаги восстановлены по центрам клавиш из замера.
Сохраняется в analysis/kbd_geom.json для sim-ов.
"""
import json

LETTERS_1 = list("йцукенгшщзхъ")   # 12
LETTERS_2 = list("фывапролджэ")    # 11
LETTERS_3 = list("ячсмитьбюё")      # 11
DIGITS = list("1234567890,.")      # 12

keys = []

def add(kid, x, y, w, h):
    keys.append({"key": kid, "x": x, "y": y, "w": w, "h": h})

# Сервисная строка (stretch 2,2,2,2,1,1; inner 2544-40=2504 на 6 кнопок)
svc = [("copy",2),("clear",2),("pause",2),("recalib",2),("dwell-",1),("dwell+",1)]
total = sum(s for _,s in svc)
x = 8
sw = (2560-16-5*8)/total
for kid, s in svc:
    w = round(sw*s)
    add(kid, round(x), 124, w, 115)
    x += w + 8

# Буквенные ряды
def letter_row(letters, y, h, w, step, n):
    for i, ch in enumerate(letters):
        add(f"ch:{ch}", round(8 + i*step), y, w, h)
# row1: 12 клавиш, w=206, step 212.5
letter_row(LETTERS_1, 247, 230, 206, 212.5, 12)
# row2: 11 клавиш, w=226, step 231.8
letter_row(LETTERS_2, 485, 231, 226, 231.8, 11)
# row3: 12 клавиш (11 букв + back), w=226, step 210.7
letter_row(LETTERS_3, 724, 231, 226, 210.7, 11)
add("back", round(8 + 11*210.7), 724, 226, 231)
# Цифры: 14 клавиш (12 + ? + !), w=176, step 182.3
for i, ch in enumerate(DIGITS):
    add(f"ch:{ch}", round(8 + i*182.3), 963, 176, 230)
add("ch:?", round(8 + 12*182.3), 963, 176, 230)
add("ch:!", round(8 + 13*182.3), 963, 176, 230)
# Низ: reg / space / enter
add("reg", 8, 1201, 563, 231)
add("ch: ", 577, 1201, 1406, 231)
add("enter", 1989, 1201, 563, 231)

json.dump(keys, open("/home/user/analysis/kbd_geom.json", "w"), ensure_ascii=False)
print("сохранено клавиш:", len(keys))
# санитарная проверка: диапазоны
xs = [k["x"] for k in keys]; ys = [k["y"] for k in keys]
print("x:", min(xs), "..", max(xs)+max(k["w"] for k in keys))
print("y:", min(ys), "..", max(ys)+max(k["h"] for k in keys))
