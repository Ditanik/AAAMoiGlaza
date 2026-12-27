"""Display-only gaze diagnostics and a separately armed Windows pointer."""
from collections import deque
import ctypes
import math

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from .filter_lab import create_filter


class Fixation:
    """One click per hold. Tracking loss never rearms a completed click."""
    def __init__(self, milliseconds=800, radius=36.):
        self.duration = milliseconds / 1000.
        self.radius = radius
        self.locked = None
        self.cancel()

    def cancel(self):
        self.anchor = None
        self.last = None
        self.progress = 0.

    def observe(self, point, stamp):
        if point is None or not math.isfinite(stamp):
            self.cancel()
            return False
        if self.locked:
            if math.dist(point, self.locked) < 2 * self.radius:
                return False
            self.locked = None
        if (self.last is None or not 0 < stamp - self.last <= .24
                or math.dist(point, self.anchor) > self.radius):
            self.anchor, self.start = point, stamp
        self.last = stamp
        self.progress = min(1., (stamp - self.start) / self.duration)
        if self.progress < 1:
            return False
        self.locked = point
        self.cancel()
        return True


class Signal:
    """No stimulus or mouse coordinates enter this estimator."""
    def __init__(self, size):
        self.size = size
        self.filter = create_filter("one_euro")
        self.trail = deque(maxlen=32)
        self.reset()

    def reset(self):
        self.filter.reset()
        self.trail.clear()
        self.stamp = self.raw = self.smooth = None
        self.confidence = 0.

    def update(self, observation, model):
        stamp = observation.timestamp
        if (observation.closed or any(observation.eye_closed) or observation.features is None
                or not math.isfinite(stamp)):
            self.reset()
            return
        prediction = model.predict(observation.features, observation.quality)
        if prediction is None:
            self.reset()
            return
        if self.stamp is None or not 0 < stamp - self.stamp <= .30:
            self.reset()
        self.raw = tuple(v * (n - 1) for v, n in zip(prediction.xy, self.size))
        self.confidence = prediction.confidence
        self.smooth = self.filter.update(*self.raw, stamp - (self.stamp or stamp))
        self.trail.append(self.smooth)
        self.stamp = stamp


class WindowsPointer:
    def __init__(self):
        self.user = ctypes.windll.user32

    def key(self, code):
        return bool(self.user.GetAsyncKeyState(code) & 0x8000)

    def move(self, x, y):
        QCursor.setPos(round(x), round(y))

    def click(self):
        self.user.mouse_event(0x0002 | 0x0004, 0, 0, 0, 0)


class LiveView(QWidget):
    closed = pyqtSignal()
    switch = pyqtSignal(int)
    targets = ((.23, .24), (.76, .27), (.48, .55), (.23, .76), (.78, .74))

    def __init__(self, screen, model, name, *, pointer=None, dwell=800, clicks=False):
        flags = Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint
        if pointer:
            flags |= (Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowTransparentForInput
                      | Qt.WindowType.WindowDoesNotAcceptFocus | Qt.WindowType.Tool)
        super().__init__(None, flags)
        if pointer:
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        else:
            self.setCursor(Qt.CursorShape.BlankCursor)
        self.pointer = pointer
        self.clicks = clicks
        self.paused = bool(pointer)
        self.pause_down = bool(pointer and pointer.key(0x77))
        self.armed_at = None
        self.last_good = None
        self.fixation = Fixation(dwell)
        self.geo = screen.geometry()
        self.signal = Signal((self.geo.width(), self.geo.height()))
        self.raw_visible = True
        self.trace = False
        self.filter_modes = (("one_euro", "One Euro"), ("ema", "EMA"), ("kalman", "Калман"),
                             ("guarded_euro", "С подтверждением"))
        self.mode = 0
        self.target_index = -1
        self.frames = deque(maxlen=25)
        self.replace_model(model, name)

    def replace_model(self, model, name):
        self.model, self.name = model, name
        self.frames.clear()
        self.lose("Жду свежий кадр")

    def lose(self, reason):
        self.reason = reason
        self.signal.reset()
        self.fixation.cancel()
        self.update()

    def tick(self, now):
        if self.pointer:
            if self.pointer.key(0x1B):  # global Esc also works over another program
                self.closed.emit()
                return
            down = self.pointer.key(0x77)  # F8
            if down and not self.pause_down:
                self.paused = not self.paused
                self.armed_at = now
                self.last_good = None
                self.lose("Пауза" if self.paused else "Жду свежий кадр")
            self.pause_down = down
            if (not self.paused and self.armed_at is not None
                    and now - (self.last_good if self.last_good is not None else self.armed_at) > .85):
                self.paused = True
                self.lose("Пауза")
        if self.signal.stamp is not None and now - self.signal.stamp > .25:
            self.lose("Потеряно отслеживание")

    def observe(self, observation, now):
        if self.paused:
            return
        if self.pointer and (self.armed_at is None or observation.timestamp <= self.armed_at):
            return
        if not 0 <= now - observation.timestamp < .25:
            self.lose("Задержка камеры")
            return
        self.frames.append(observation.timestamp)
        self.signal.update(observation, self.model)
        point = self.signal.smooth
        if point is None:
            self.lose(observation.message or "Глаза не видны")
            return
        if self.pointer:
            if self.signal.confidence < .70 or self.pointer.key(0x1B):
                self.lose("Недостаточная уверенность")
                return
            self.last_good = observation.timestamp
            self.pointer.move(self.geo.x() + point[0], self.geo.y() + point[1])
            if self.clicks and self.fixation.observe(point, observation.timestamp):
                self.pointer.click()
        self.update()

    def closeEvent(self, event):
        event.accept()
        self.closed.emit()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.closed.emit()
        elif key == Qt.Key.Key_R:
            self.raw_visible = not self.raw_visible
        elif key == Qt.Key.Key_F and not self.pointer:
            self.mode = (self.mode + 1) % len(self.filter_modes)
            self.signal.filter = create_filter(self.filter_modes[self.mode][0])
            self.lose("Жду свежий кадр")
        elif key == Qt.Key.Key_T:
            self.trace = not self.trace
        elif key == Qt.Key.Key_Space:
            self.target_index = (self.target_index + 2) % (len(self.targets) + 1) - 1
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.switch.emit(1 if key == Qt.Key.Key_Right else -1)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.pointer:
            p.fillRect(self.rect(), QColor("#243331"))
        signal = self.signal
        target = None
        if self.target_index >= 0:
            target = tuple(a * (b - 1) for a, b in zip(self.targets[self.target_index], signal.size))
            p.setPen(QPen(QColor("#c6d6d1"), 2))
            p.drawEllipse(QPointF(*target), 23, 23)
            p.drawEllipse(QPointF(*target), 3, 3)
        info = self.name
        if self.paused:
            info += "   ·   Пауза"
        elif signal.smooth is None:
            info += "   ·   " + self.reason
        else:
            x, y = signal.smooth
            if self.trace:
                for i, point in enumerate(signal.trail):
                    p.setPen(QPen(QColor(132, 213, 190, 18 + 7*i), 4))
                    p.drawPoint(QPointF(*point))
            if self.raw_visible and not self.pointer:
                p.setPen(QPen(QColor("#ffc48a"), 2))
                p.drawEllipse(QPointF(*signal.raw), 11, 11)
            p.setPen(QPen(QColor("#142d28"), 2))
            p.setBrush(QColor("#8ee7ca"))
            p.drawEllipse(QPointF(x, y), 8, 8)
            if self.fixation.progress:
                p.setPen(QPen(QColor("#ffbc75"), 4))
                p.drawArc(QRectF(x-19, y-19, 38, 38), 90*16, int(-5760*self.fixation.progress))
            info += f"   ·   Уверенность {signal.confidence:.0%}"
            if len(self.frames) > 1 and self.frames[-1] > self.frames[0]:
                info += f"   ·   {(len(self.frames)-1)/(self.frames[-1]-self.frames[0]):.1f} кадр/с"
            if target:
                info += f"   ·   Ошибка до цели {math.dist(signal.raw, target):.0f} px (исходная)"
        p.setFont(QFont("Segoe UI", 11))
        if self.pointer:
            mode = "С нажатием" if self.clicks else "Без нажатия"
            help_text = f"{mode}    ·    F8 — пуск / пауза    ·    Esc — отключить"
            p.fillRect(0, 0, min(self.width(), 700), 64, QColor(22, 38, 35, 222))
        else:
            help_text = ("← → метод   ·   R кольцо   ·   T след   ·   Пробел цель   ·   Esc выход"
                         f"   ·   F фильтр ({self.filter_modes[self.mode][1]})")
        p.setPen(QColor("#c6d6d1"))
        p.drawText(14, 24, info)
        p.drawText(14, 50, help_text)
        p.end()
