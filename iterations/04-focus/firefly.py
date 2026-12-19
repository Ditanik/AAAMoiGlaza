"""Firefly · Windows / PyQt6. No camera frames are written to disk."""
import sys
import random
import json
import time
from pathlib import Path
from collections import deque
import numpy as np
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal, QRectF, QPointF
from PyQt6.QtGui import QPainter, QColor, QPen, QFont, QRadialGradient
from PyQt6.QtWidgets import QApplication, QWidget
from motion import observe, stable, select
from training import GROUPS, ROUNDS, Predictor, evaluate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "01-personal"))
clock = time.perf_counter
PROFILE = HERE / "firefly_profile.npz"
ARROWS = [Qt.Key.Key_Left, Qt.Key.Key_Up, Qt.Key.Key_Right, Qt.Key.Key_Down]
LOG = HERE / "focus_results.json"
PROMPTS = [
    ("Светлячок", "Следи за огоньком. Зелёное кольцо заполняется при фиксации взгляда."),
    ("Стрелки", "Немного смени позу. Смотри на стрелку и нажимай такую же на клавиатуре."),
    ("Проверка", "Следи за огоньком как в первом раунде. Нажимать ничего не нужно.")]


class Camera(QThread):
    sample = pyqtSignal(float, object)
    note = pyqtSignal(str)

    def run(self):
        import cv2
        cap = None
        try:
            from camera_pick import find_camera
            from gaze.tracker import FaceTracker
            idx, name = find_camera()
            if idx < 0:
                raise RuntimeError("Камера недоступна. Закрой другие приложения с камерой.")
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            with FaceTracker() as tracker:
                self.note.emit(name)
                print("Camera", name, flush=True)
                first = True
                while not self.isInterruptionRequested():
                    ok, frame = cap.read()
                    t = clock()
                    if not ok:
                        raise RuntimeError("Потерян видеопоток")
                    frame = cv2.flip(frame, 1)
                    lm, pose = tracker.process_full(frame, timestamp_ms=int(t*1000))
                    v = observe(lm, frame.shape, pose)
                    if first and v is not None:
                        print("Tracking ready", flush=True)
                        first = False
                    self.sample.emit(t, v)
        except Exception as e:
            print(str(e), file=sys.stderr, flush=True)
            self.note.emit(str(e))
        finally:
            if cap is not None:
                cap.release()


class Window(QWidget):
    def __init__(self, camera=True):
        super().__init__()
        self.setWindowTitle("АААМоиГлаза · Фокус 04")
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.frames = deque()
        self.last = 0
        self.note = "Подключаю камеру…"
        self.text = ""
        self.group = None
        self.model = None
        self.worker = None
        self.reset()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)
        if camera:
            self.worker = Camera()
            self.worker.sample.connect(self.frame)
            self.worker.note.connect(self.message)
            self.worker.start()

    def message(self, s):
        self.note = s

    def reset(self):
        self.train, self.check = [], []
        self.model = None
        self.feedback = ""
        self.error_until = 0
        self.live = False
        self.round = 0
        self.mode = "ready"
        self.pos = np.array([.5, .5])
        self.frames.clear()
        self.cancel()

    def cancel(self):
        self.key = None
        self.progress = 0
        self.since = 0

    def start(self):
        print("Round", self.round+1, flush=True)
        self.mode = "fly"
        self.index = 0
        self.move()

    def move(self):
        self.origin = self.pos.copy()
        self.target = ROUNDS[self.round][self.index]
        self.duration = .38 + .72*np.linalg.norm(self.target-self.origin)
        self.depart = clock()
        self.frames.clear()
        self.samples = []
        self.arrow = random.randrange(4)
        self.armed = False
        self.progress = 0

    def frame(self, t, v):
        if v is None or t-self.last > .22 or clock()-t > .22:
            self.frames.clear()
            self.cancel()
            if self.mode == "keys" and v is None:
                self.release = None
            if self.mode == "fly":
                self.samples.clear()
                self.armed = False
            if v is None or clock()-t > .22:
                self.last = 0
                return
        self.last = t
        self.frames.append((t, v))
        while self.frames and t-self.frames[0][0] > .24:
            self.frames.popleft()
        if self.mode == "fly" and t > self.depart+self.duration+.23:
            if not stable(self.frames):
                self.samples.clear()
                self.progress = 0
                self.armed = False
                return
            self.samples.append((t, v))
            self.samples = [(u,a) for u,a in self.samples if t-u <= .72]
            self.progress = min(1., (t-self.samples[0][0])/.48)
            if self.progress >= 1 and len(self.samples) >= 5:
                a = np.array([a for _,a in self.samples])
                # Do not train on a saccade, even when the head is still.
                if np.any(np.median(np.abs(a[:,:2]-np.median(a[:,:2],0)),0) > [.019,.016]):
                    self.progress = .75
                    self.armed = False
                    return
                if self.round == 1:
                    self.armed = True
                else:
                    self.accept_sample(a)

    def accept_sample(self, a):
        (self.check if self.round == 2 else self.train).append(np.median(a, axis=0))
        self.mode = "spark"
        self.spark = clock()

    def advance(self):
        self.index += 1
        if self.index < len(ROUNDS[self.round]):
            self.mode = "fly"
            self.move()
            return
        self.round += 1
        if self.round < 3:
            self.model = Predictor(self.train, np.vstack(ROUNDS[:self.round]))
            self.mode = "ready"
            self.feedback = ""
            return
        size = np.array([self.width(), self.height()])
        self.results = evaluate(self.model, self.check, size)
        error = (self.model.predict(self.check)-ROUNDS[2])*size
        bias = np.median(error, axis=0)
        spread = np.median(np.linalg.norm(error-bias, axis=1))
        self.diag = f"Сдвиг X {bias[0]:+.0f}   Y {bias[1]:+.0f} px     ·     Разброс {spread:.0f} px"
        print("Report", self.results, flush=True)
        try:
            LOG.write_text(json.dumps(dict(size=size.tolist(), features=self.model.cols,
                error_xy=error.round(1).tolist(), hits=int(self.results[0]),
                supported=[self.model.supported(v) for v in self.check]),indent=2))
        except OSError:
            self.note = "Не удалось записать отчёт"
        self.mode = "report"
        self.cancel()

    def enter_keys(self):
        self.mode = "keys"
        self.group = None
        self.frames.clear()
        self.cancel()
        self.block = clock()+.45
        self.release = None

    def labels(self):
        if self.group is None:
            return [*GROUPS, "Пробел", "⌫"]
        return [*GROUPS[self.group], "Назад", "Пробел", "⌫", "↵"]

    def press(self, k):
        label = self.labels()[k]
        if self.group is None and k < 7:
            self.group = k
        else:
            if label == "⌫":
                self.text = self.text[:-1]
            elif label != "Назад":
                self.text += {"Пробел":" ", "↵":"\n"}.get(label, label)
            self.group = None
        self.cancel()
        self.block = clock()+.4
        self.release = k

    def tick(self):
        now = clock()
        self.live = now-self.last < .22 and bool(self.frames)
        if self.mode == "fly":
            u = min(1., (now-self.depart)/self.duration)
            self.pos = self.origin + (self.target-self.origin)*u*u*(3-2*u)
        elif self.mode == "spark" and now-self.spark >= .21:
            self.advance()
        elif self.mode == "keys":
            k = select(self.frames, self.model) if self.live else None
            if k is not None and k != self.release:
                self.release = None
            if k is None or now < self.block or k == self.release:
                self.cancel()
            elif k != self.key:
                self.key, self.since, self.progress = k, now, 0
            else:
                self.progress = min(1., (now-self.since)/.85)
                if self.progress >= 1:
                    self.press(k)
        self.update()

    def keyPressEvent(self, e):
        if e.isAutoRepeat():
            return
        key = e.key()
        if e.nativeVirtualKey() in (67, 76, 82, 84):
            key = e.nativeVirtualKey()
        if key == Qt.Key.Key_Escape:
            self.close()
        elif self.mode == "fly" and self.round == 1 and key in ARROWS:
            if key != ARROWS[self.arrow]:
                self.error_until = clock()+.32
                return
            if self.armed and clock()-self.last < .22:
                a = [v for t,v in self.samples if .08 <= clock()-t <= .60]
                if len(a) >= 3:
                    self.accept_sample(a)
        elif key == Qt.Key.Key_C and self.mode == "ready" and self.round == 2:
            if clock()-self.last < .22 and stable(self.frames):
                ok = self.model.recenter(np.median([v for _,v in self.frames],axis=0))
                self.feedback = "Центр обновлён" if ok else "Слишком большой сдвиг"
            else:
                self.feedback = "Сначала задержи взгляд на центре"
        elif key == Qt.Key.Key_T and self.mode == "report":
            self.round, self.check, self.mode = 2, [], "ready"
        elif key == Qt.Key.Key_R:
            self.reset()
        elif key == Qt.Key.Key_L and self.mode == "ready" and self.round == 0 and PROFILE.exists():
            with np.load(PROFILE, allow_pickle=False) as f:
                self.train = list(f["x"])
                offset = f["offset"]
            self.model = Predictor(self.train, np.vstack(ROUNDS[:2]))
            self.model.offset = offset
            self.round, self.check = 2, []
        elif key == Qt.Key.Key_Space:
            if self.mode == "ready" and self.frames and clock()-self.last < .22:
                self.start()
            elif self.mode == "report" and self.results[0] >= 8:
                np.savez(PROFILE, x=self.train, offset=self.model.offset)
                self.enter_keys()
            elif self.mode == "keys":
                self.mode = "pause"
                self.cancel()
            elif self.mode == "pause":
                self.enter_keys()

    def closeEvent(self, e):
        if self.worker:
            self.worker.requestInterruption()
            if not self.worker.wait(100):
                e.ignore()
                QTimer.singleShot(150, self.close)
                return
        e.accept()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#08121f"))
        def line(y, text, size=17, color="#b4c6df"):
            p.setFont(QFont("Segoe UI", size))
            p.setPen(QColor(color))
            p.drawText(QRectF(0, y*h-35, w, 70), Qt.AlignmentFlag.AlignCenter, text)
        mint = "#65f5bf"
        if self.mode in ("fly", "spark"):
            x, y = self.pos*[w,h]
            center = QPointF(x,y)
            color = QColor("#ffba70" if not getattr(self,"live",False) else
                           mint if self.progress else "#77caff")
            glow = QRadialGradient(center, 66)
            glow.setColorAt(0, color)
            glow.setColorAt(1, QColor(0,0,0,0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(glow)
            p.drawEllipse(center, 66, 66)
            p.setBrush(QColor("white"))
            if self.round == 1 and self.armed and self.mode == "fly":
                p.setBrush(QColor("#812538" if clock()<self.error_until else "#0a2637"))
                p.drawEllipse(center, 28, 28)
                p.setFont(QFont("Segoe UI Symbol", 23))
                p.setPen(QColor("white"))
                p.drawText(QRectF(x-25,y-26,50,50),Qt.AlignmentFlag.AlignCenter,"←↑→↓"[self.arrow])
            else:
                p.drawEllipse(center, 7, 7)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(color, 3))
            p.drawArc(QRectF(x-25,y-25,50,50), 1440, -int(5760*self.progress))
            if self.mode == "spark":
                r = 30 + 90*(clock()-self.spark)
                for a in np.arange(8)*np.pi/4:
                    p.drawEllipse(QPointF(x+r*np.cos(a),y+r*np.sin(a)), 2, 2)
            for i in range(len(ROUNDS[self.round])):
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(mint if i < self.index else "#31445c"))
                p.drawEllipse(QPointF(w/2+(i-(len(ROUNDS[self.round])-1)/2)*15,h-18),3,3)
            return
        if self.mode == "keys":
            line(.048, self.text[-42:].replace("\n"," ↵ ") or "Смотри на группу букв", 22, "white")
            if not self.live:
                line(.103, "Нет устойчивого сигнала", 11, "#ffba70")
            elif self.release is not None:
                line(.103, "Для той же зоны моргни или посмотри на другую", 11)
            elif not self.model.supported(self.frames[-1][1]):
                line(.103, "Поза вне калибровки · вернись ближе к центру", 11, "#ffba70")
            for i, s in enumerate(self.labels()):
                box = QRectF(i%3*w/3, (.13+i//3*.29)*h, w/3, .29*h).adjusted(6,6,-6,-6)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#175453" if self.key==i else "#14263c"))
                p.drawRoundedRect(box, 18,18)
                p.setPen(QColor("white"))
                p.setFont(QFont("Segoe UI", 30))
                p.drawText(box, Qt.AlignmentFlag.AlignCenter, s)
                if i == self.key:
                    p.fillRect(QRectF(box.x()+12,box.bottom()-10,(box.width()-24)*self.progress,4),QColor(mint))
            return
        line(.16, "С В Е Т Л Я Ч О К    /    0 4", 13, mint)
        if self.mode == "ready":
            title, desc = PROMPTS[self.round]
            if not self.round:
                line(.29, "1 / 3    •    15 целей", 15)
                line(.40, title, 30, "white")
                line(.51, desc)
                line(.64, "Пробел   ·   начать" if self.live else "Жду открытые глаза", 20, mint)
                line(.76, self.note, 12)
                if PROFILE.exists():
                    line(.84, "L   ·   проверить сохранённую модель", 14)
            else:
                line(.23, f"{self.round+1} / 3    •    {title}    •    {len(ROUNDS[self.round])} целей", 19, "white")
                line(.30, desc, 14)
                p.setPen(QPen(QColor("#7791a5"),2))
                for x in (.12,.5,.88):
                    for y in (.1,.5,.72):
                        p.drawEllipse(QPointF(w*x,h*y),5,5)
                line(.79, "Пробел   ·   продолжить" if self.live else "Жду открытые глаза", 16, mint)
                if self.round == 2:
                    line(.86, self.feedback or "Если есть сдвиг, смотри в центр и нажми C", 13)
        elif self.mode == "report":
            hits, med, p90 = self.results
            line(.38, f"Попадания по зонам    {hits} / 9", 30, "white")
            line(.51, f"Медиана   {med:.0f} px      ·      90-й процентиль   {p90:.0f} px")
            line(.58, self.diag, 14)
            line(.67, "Пробел   ·   сохранить и печатать" if hits>=8 else
                 "Ввод заблокирован. Нажми R для повторной тренировки.", 18, mint)
            line(.78, "T   ·   повторить только проверку", 14)
        else:
            line(.45, "Пауза", 32, "white")
            line(.58, "Пробел   ·   продолжить", 18, mint)
        line(.93, "R   ·   заново          Esc   ·   выход", 13)
        if self.model is not None and self.live and self.frames:
            line(.045, "Бирюзовая точка — прогноз взгляда    ·    Красная — вне диапазона", 12)
            a = np.median([v for _,v in self.frames], axis=0)
            q = self.model.predict(a)
            ok = self.model.supported(a) and np.all((q>=0)&(q<=1))
            dot = QPointF(*np.clip(q*[w,h],14,[w-14,h-14]))
            p.setBrush(QColor("#ff8372" if not ok else "#4df2df"))
            p.setPen(QPen(QColor("#091321"),2))
            p.drawEllipse(dot,10,10)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("white"),2))
            p.drawEllipse(dot,13,13)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = Window()
    win.showFullScreen()
    sys.exit(app.exec())
