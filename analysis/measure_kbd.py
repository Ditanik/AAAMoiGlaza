import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import sys
sys.path.insert(0, "/home/user/aaaglaza")
from PyQt6.QtWidgets import QApplication
from keyboard_widget import KeyboardWidget

app = QApplication(sys.argv)
w = KeyboardWidget()
W, H = 2560, 1440
w.setGeometry(0, 0, W, H)
w.show()
w.adjustSize()
# принудительно пересчитать раскладку под полный размер
w.setFixedSize(W, H) if False else w.resize(W, H)
app.processEvents()

print(f"Виджет клавиатуры geometry: {w.geometry().x()},{w.geometry().y()} "
      f"{w.geometry().width()}x{w.geometry().height()}")
print(f"sizeHint: {w.sizeHint().width()}x{w.sizeHint().height()}")
ys = []
print(f"{'key':10s} {'x':>5s} {'y':>5s} {'w':>5s} {'h':>5s} {'cx':>5s} {'cy':>5s}")
for b in w.keys:
    g = b.geometry()
    cx, cy = g.x() + g.width()/2, g.y() + g.height()/2
    ys.append(cy)
    print(f"{b.key_id:10s} {g.x():5d} {g.y():5d} {g.width():5d} {g.height():5d} {cx:5.0f} {cy:5.0f}")
print(f"\nКлавиатура занимает y от {min(ys)-0:.0f} до {max(ys)+0:.0f} "
      f"(центр экрана y=720)")
print(f"Высота зоны клавиш: {max(ys)-min(ys):.0f} px из {H}")
