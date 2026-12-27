"""Full-screen stimuli. Sampling uses capture time and the painted target history."""

from time import monotonic
from math import sin, cos
from PyQt6.QtCore import Qt, QPointF, QRectF, QEvent
from PyQt6.QtGui import QPainter, QColor, QPen
from PyQt6.QtWidgets import QWidget
import numpy as np
from .calibration import CHECK, GRID, EXTENDED, POSE, PATHS, Fixation, predict
from .runtime import Filter

MODES = ["9 точек", "13 точек", "13 с изменением позы", "Движение · 6 проходов"]
SCENARIOS = [
    "Независимая проверка",
    "Неподвижная цель",
    "Сопровождение",
    "Крупные кнопки",
    "Буквы",
    "Удержание",
    "Поворот головы",
    "Расстояние",
]
LIVE = "Живой просмотр"
CAL = "Калибровка"
POSE_HINT = [
    "Поверните голову немного влево",
    "Поверните немного вправо",
    "Сядьте чуть дальше",
    "Придвиньтесь чуть ближе",
]


class Stage(QWidget):
    def __init__(self, owner, task, mode, profile, smooth):
        super().__init__(owner, Qt.WindowType.Window)
        self.host, self.task, self.mode = owner, task, mode
        self.settings = owner.key()
        self.cm = [f.value() for f in owner.physical]
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.profile, self.smooth = profile, smooth
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.filter = Filter()
        self.raw = self.filtered = None
        self.message = ""
        self.rows, self.groups, self.selections = [], [], []
        self.elapsed = self.index = self.captured = 0
        self.last_frame = self.started = monotonic()
        self.motion = task == CAL and mode == 3
        self.keys = []
        self.targets = CHECK
        self.duration = 2.25
        self.grace = 0.65
        if task == CAL:
            self.targets = (GRID, EXTENDED, POSE, PATHS)[mode]
        elif task == SCENARIOS[1]:
            self.targets = CHECK[:3]
        elif task in (SCENARIOS[2], SCENARIOS[5]):
            self.targets = [CHECK[4]]
            self.duration = 14 if task == SCENARIOS[2] else 9
        elif task in SCENARIOS[3:5]:
            cols, rows, labels = (
                (3, 2, "123456")
                if task == SCENARIOS[3]
                else (8, 4, "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
            )
            self.keys = [
                (
                    (0.05 + 0.9 * (i % cols + 0.5) / cols, 0.16 + 0.76 * (i // cols + 0.5) / rows),
                    0.85 / cols,
                    0.69 / rows,
                    label,
                )
                for i, label in enumerate(labels)
            ]
            self.targets = [
                self.keys[i][0]
                for i in ([0, 4, 2, 3, 1, 5] if cols == 3 else [11, 0, 16, 6, 25, 19, 30, 3])
            ]
            self.duration = 3.5
        elif task in SCENARIOS[6:]:
            self.targets = [CHECK[4]] * 3
            self.grace, self.duration = 1.65, 4.5
        self.reset()

    def reset(self):
        self.since = None
        self.painted = []
        self.block = []
        self.retry = False
        self.choice = self.hover = None
        self.hover_t = self.hover_last = 0
        self.message = ""
        self.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        elif self.task == CAL and event.key() == Qt.Key.Key_Space:
            self.reset()

    def closeEvent(self, event):
        if self.host.stage is self:
            self.host.stage = None
        super().closeEvent(event)

    def changeEvent(self, event):
        super().changeEvent(event)
        if (
            event.type() == QEvent.Type.ActivationChange
            and not self.isActiveWindow()
            and self.isVisible()
            and getattr(self, "since", None) is not None
        ):
            self.close()

    def advance(self):
        self.index += 1
        if self.index == len(self.targets):
            self.close()
            self.host.completed(self)
        else:
            self.reset()

    def target(self, elapsed):
        val = self.targets[self.index]
        if self.motion:
            start, end = map(np.array, val)
            return tuple(start + (end - start) * np.clip((elapsed - 0.8) / 4, 0, 1))
        if self.task == SCENARIOS[2]:
            return (0.5 + 0.38 * sin(elapsed * 0.95), 0.5 + 0.32 * cos(elapsed * 1.52))
        return val

    def at(self, t):
        return next((xy for ts, xy in reversed(self.painted) if ts <= t), None)

    def tick(self, now):
        if not self.isVisible() or self.isMinimized() or self.settings != self.host.key():
            self.close()
            return
        if now - self.last_frame > 0.55:
            self.raw = self.filtered = None
            self.message = "Нет свежего кадра"
        if self.since is not None and not self.retry:
            dt = now - self.since
            if self.motion and dt >= 5.1:
                if len(self.block) >= 12 and len({b[2] for b in self.block}) == 4:
                    self.groups.append(self.block)
                    self.advance()
                    return
                self.retry = True
            elif self.task == CAL and not self.motion and dt > 10:
                self.retry = True
            elif self.task not in (CAL, LIVE) and dt > self.duration + 0.25:
                if self.host.worker:
                    self.captured += self.host.worker.capture.count_between(
                        self.since + self.grace, self.since + self.duration
                    )
                if self.keys:
                    self.selections.append(
                        dict(expected=self.key_at(self.targets[self.index]), selected=self.choice)
                    )
                self.advance()
                return
        self.update()

    def key_at(self, xy):
        if xy is not None:
            for (x, y), w, h, text in self.keys:
                if abs(xy[0] - x) <= w / 2 and abs(xy[1] - y) <= h / 2:
                    return text

    def consume(self, s):
        if (
            not self.isVisible()
            or self.isMinimized()
            or self.retry
            or self.since is None
            or s.t < self.since
        ):
            return
        self.last_frame = s.t
        dt = s.t - self.since
        x = s.features if monotonic() - s.t < 0.5 else None
        self.message = (
            ""
            if x is not None
            else (s.obs.message if s.obs.features is None else "Нет надёжного прогноза")
        )
        if self.task == CAL:
            if self.motion:
                if 1.04 <= dt < 4.8 and x is not None:
                    labels = [self.at(s.t - lag) for lag in (0, 0.12, 0.24)]
                    if all(v is not None for v in labels):
                        self.block.append((x, labels, int(dt - 0.8)))
                return
            if self.mode == 2 and self.index >= 9 and x is not None:
                yaw, scale = s.obs.features[4], s.obs.features[-1]
                base = self.neutral
                if self.index == 9:
                    self.left_delta = yaw - base[0]
                ok = [
                    abs(yaw - base[0]) > 0.065,
                    (yaw - base[0]) * self.left_delta < -0.004,
                    scale < base[1] * 0.94,
                    scale > base[1] * 1.06,
                ][self.index - 9]
                if not ok:
                    x = None
                    self.message = "Изменение позы пока недостаточно"
            group = self.fix.push(s.t, s.obs.features, x)
            self.message = self.message or self.fix.message
            if group is not None:
                if self.index == 0:
                    self.neutral = np.median(
                        [np.asarray(a[1])[[4, 9]] for a in self.fix.window], axis=0
                    )
                self.groups.append(group)
                self.advance()
            return
        self.raw = predict(self.profile["model"], x) if x is not None else None
        if self.raw is not None and not np.isfinite(self.raw).all():
            self.raw = None
            self.message = "Некорректный прогноз"
        self.filtered = self.filter.update(s.t, self.raw)
        if self.task == LIVE or dt < self.grace or dt > self.duration:
            return
        target = self.at(s.t)
        if target is None:
            return
        xy = self.raw
        if self.keys:
            key = self.key_at(xy)
            hit = key == self.key_at(target)
            if key != self.hover or s.t - self.hover_last > 0.35:
                self.hover, self.hover_t = key, s.t
            self.hover_last = s.t
            if key and not self.choice and s.t - self.hover_t >= 0.45:
                self.choice = key
        else:
            hit = xy is not None and bool(np.all(np.abs(xy - target) <= (0.055, 0.075)))
        self.rows.append(
            dict(
                t=s.t - self.started,
                trial=self.index,
                target=list(target),
                pred=None if xy is None else xy.tolist(),
                hit=hit,
                pose=list(s.obs.features[4:]) if s.obs.features else None,
                latency_ms=s.latency,
                cpu=s.cpu,
                ram=s.ram,
                fps=s.fps,
                gpu_mib=getattr(s, "gpu_mib", None),
            )
        )

    def paintEvent(self, event):
        if self.index >= len(self.targets):
            return
        now = monotonic()
        if self.since is None:
            self.since = now
            self.fix = Fixation(now)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#192432"))
        w, h = self.width(), self.height()

        def dot(xy, color, r):
            x, y = xy
            if 0 <= x <= 1 and 0 <= y <= 1:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(color))
                p.drawEllipse(QPointF(x * w, y * h), r, r)

        hint = ""
        if self.task == LIVE:
            hint = "Оранжевый — исходный" + ("   •   голубой — сглаженный" if self.smooth else "")
            if self.raw is not None:
                dot(self.raw, "#ffa23d", 7)
                if self.smooth:
                    dot(self.filtered, "#49ddff", 5)
                if np.any((self.raw < 0) | (self.raw > 1)):
                    hint += "   •   прогноз за экраном: %.2f, %.2f" % tuple(self.raw)
        else:
            xy = self.target(now - self.since)
            self.painted.append((now, xy))
            hint = f"{self.task}   {self.index + 1}/{len(self.targets)}   "
            if self.task == CAL and self.mode == 2 and self.index >= 9:
                hint += POSE_HINT[self.index - 9]
            elif self.task in SCENARIOS[6:]:
                cues = POSE_HINT[:2] if self.task == SCENARIOS[6] else POSE_HINT[2:]
                hint += (["Обычная поза"] + cues)[self.index]
            elif self.keys:
                hint += "Удерживайте взгляд на выделенной клавише"
            else:
                hint += "Следите за точкой"
            for (x, y), kw, kh, label in self.keys:
                rect = QRectF((x - kw / 2) * w, (y - kh / 2) * h, kw * w, kh * h)
                p.fillRect(rect, QColor("#007c75" if (x, y) == xy else "#36475d"))
                p.setPen(QPen(QColor("white")))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)
            if not self.keys:
                dot(xy, "#69e7cc", 14)
                dot(xy, "#192432", 6)
                dot(xy, "white", 2)
        p.setPen(QColor("white"))
        p.drawText(20, 30, hint)
        footer = "Esc — выход    " + ("Пробел — повтор    " if self.task == CAL else "")
        p.drawText(
            20,
            h - 18,
            footer + ("Недостаточно данных. Нажмите пробел" if self.retry else self.message),
        )
