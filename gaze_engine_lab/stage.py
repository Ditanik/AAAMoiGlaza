"""Full-screen stimuli. Sampling uses capture time and the painted target history."""

from time import monotonic
from math import sin, cos
from PyQt6.QtCore import Qt, QPointF, QRectF, QEvent
from PyQt6.QtGui import QPainter, QColor, QPen
from PyQt6.QtWidgets import QWidget
import numpy as np
from .calibration import CHECK, GRID, EXTENDED, POSE, PATHS, Fixation, predict
from .runtime import Filter
from .personal import PERSONAL, ROUTE, TRAIN, controls, FINAL, FRESH
from .precision import ZOOM_TASK, ZOOM_POINTS, Focus, Lens, inside,RELATIVE,RELATIVE_POINTS
from .head import HEAD_TEST, TEST_POINT, CUES, pose_ok

MODES = ["9 точек", "13 точек", "13 с изменением позы", "Движение · 6 проходов",ROUTE]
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
        self.personal = self.settings["engine"]==PERSONAL
        if self.personal:
            from .fixfilter import GazeFilter
            self.filter = GazeFilter()
        self.comparison = {}
        self.aligning = False
        self.full_head = False
        self.turn_start = 5
        self.turn_tip = ""
        self.neutral_angles = []
        self.zoom = task==ZOOM_TASK
        self.zoom_trials = []
        self.anchor_times = []
        self.unconfirmed = []
        self.focus = Focus()
        self.lens = Lens()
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
        if task==RELATIVE:
            self.targets = RELATIVE_POINTS
        elif self.zoom:
            self.targets = ZOOM_POINTS
            self.grace,self.duration = .75,1.9
        elif task==HEAD_TEST:
            self.targets = [TEST_POINT]*5
            self.grace,self.duration = 1.65,3.55
        elif task == CAL:
            self.targets = (GRID, EXTENDED, POSE, PATHS, TRAIN)[mode]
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
        elif self.personal and profile and "alignment" in profile["model"]:
            self.targets = FRESH
        self.reset()

    def reset(self):
        self.since = None
        self.painted = []
        self.block = []
        self.retry = False
        self.choice = self.hover = None
        self.hover_t = self.hover_last = 0
        self.message = ""
        self.turn_tip = ""
        self.anchoring = self.task==RELATIVE
        self.wait_turn = self.task==HEAD_TEST and self.index>0
        self.pose_since = None
        if self.zoom:
            self.focus = Focus()
            self.lens = Lens()
            self.first = None
        self.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        elif (self.task == CAL or self.anchoring) and event.key() == Qt.Key.Key_Space:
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
            if not (self.task==CAL and self.personal or self.aligning and self.task in (SCENARIOS[0],HEAD_TEST)):
                self.close()
            self.host.completed(self)
        else:
            self.reset()

    def start_check(self,profile):
        """Continue fullscreen so a completed fit cannot be mistaken for a test."""
        self.profile = profile
        self.task = SCENARIOS[0]
        self.targets = FINAL if self.full_head else FRESH if self.aligning else CHECK
        self.index = 0
        self.groups.clear()
        self.started = monotonic()
        self.reset()

    def start_zoom(self):
        self.task = ZOOM_TASK
        self.targets = ZOOM_POINTS
        self.zoom = True
        self.index = self.captured = 0
        self.rows = []
        self.comparison = {}
        self.started = monotonic()
        self.grace,self.duration = .75,1.9
        self.reset()

    def start_head_test(self):
        self.task = HEAD_TEST
        self.targets = [TEST_POINT]*5
        self.rows = []
        self.comparison = {}
        self.index = self.captured = 0
        self.started = monotonic()
        self.grace,self.duration = 1.65,3.55
        self.reset()

    def guide(self,s,dt):
        test = self.task==HEAD_TEST
        i = self.index if test else self.index-self.turn_start+1
        angles = getattr(s,"angles",None)
        if angles is None and s.obs.features is not None:
            angles = s.obs.features[4:7]
        if test and i==0:
            if dt>=self.grace and angles is not None and s.features is not None:
                self.neutral_angles.append(angles[:2])
            return
        if i<=0:
            return
        if angles is None:
            self.turn_tip = "Лицо пропало. Уменьшите поворот"
            self.pose_since = None
            return
        if test and not self.neutral_angles:
            self.turn_tip = "Нет нейтральной позы"
            return
        origin = np.median(self.neutral_angles,0) if test else np.median(
            self.groups[self.turn_start-1 if self.full_head else 0][:,4:6],axis=0)
        delta = np.degrees(np.asarray(angles[:2])-origin)
        if i==5:
            self.turn_tip = f"Вернитесь к 0°  •  отклонение {np.max(abs(delta)):.1f}°"
            return
        axis = 0 if i<=2 else 1
        angle = abs(delta[axis])
        lo,hi = (4,8) if i<=2 else (3,6)
        status = "ещё немного" if angle<lo else ("уменьшите" if angle>hi else "удерживайте")
        reverse = False
        if i in (2,4):
            if test:
                prev = [r["pose"][axis] for r in self.rows if r["trial"]==i-1 and r["pose"]]
            else:
                prev = self.groups[-1][:,4+axis]
            if len(prev) and (np.median(prev)-origin[axis])*delta[axis]>0:
                status = "поверните в другую сторону"
                reverse = True
        if test and self.wait_turn:
            if not reverse and lo<=angle<=hi and s.features is not None:
                if self.pose_since is None:
                    self.pose_since = s.t
                if s.t-self.pose_since>=.32:
                    self.wait_turn = False
                    self.since = None
                    self.update()
            else:
                self.pose_since = None
        self.turn_tip = f"{angle:.1f}°  /  нужно {lo}–{hi}°   •   {status}"

    def zoom_step(self,now):
        point = self.focus.fixation(now)
        if point is None:
            if now-self.since<4:
                self.message = "Удерживайте взгляд на точке"
                return
        elif self.lens.level==0:
            self.first = point.tolist()
        if point is not None and self.lens.level<2:
            self.lens.magnify(point)
            if inside(self.lens.onscreen(self.targets[self.index])):
                self.since = None
                self.focus = Focus()
                self.message = ""
                self.update()
                return
            point = None
        final = self.lens.original(point).tolist() if point is not None else None
        self.zoom_trials.append(dict(target=self.targets[self.index],first=self.first,final=final,t=now-self.started))
        self.advance()

    def target(self, elapsed):
        if self.anchoring:
            return (.5,.5)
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
            if self.anchoring:
                if dt>10:
                    self.retry=True
                self.update()
                return
            if self.wait_turn:
                if dt>8:
                    self.unconfirmed.append(self.index)
                    self.wait_turn=False
                    self.since=None
                self.update()
                return
            if self.zoom and dt>=self.duration:
                self.zoom_step(now)
                return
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
        if self.task==HEAD_TEST or (self.aligning and self.task==CAL):
            self.guide(s,dt)
            if self.wait_turn or self.since is None:
                return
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
            if self.aligning and self.index>=self.turn_start and x is not None:
                neutral = np.median(self.groups[self.turn_start-1 if self.full_head else 0][:,4:6],0)
                previous = np.median(self.groups[-1][:,4:6],0)
                turn = self.index-self.turn_start+1
                if not pose_ok(turn,x[4:6],neutral,previous):
                    x = None
                    self.message = "Нужен небольшой поворот, взгляд на точке"
            elif self.mode == 2 and self.index >= 9 and x is not None:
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
        if self.anchoring:
            group = self.fix.push(s.t,s.obs.features,self.raw)
            self.message = self.message or self.fix.message
            if group is not None:
                self.origin = np.median(group,0)
                self.anchor_times.append(dt)
                self.anchoring = False
                self.since = None
                self.painted = []
                self.update()
            return
        if self.zoom:
            if dt>=self.grace:
                self.focus.add(s.t,self.raw)
            return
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
                pose=list(s.obs.features[4:]) if s.obs.features is not None else None,
                latency_ms=s.latency,
                cpu=s.cpu,
                ram=s.ram,
                fps=s.fps,
                gpu_mib=getattr(s, "gpu_mib", None),
            )
        )
        if self.task==RELATIVE:
            self.comparison.setdefault("Без привязки к центру",[]).append(self.rows[-1].copy())
            for axis, name in enumerate(("Привязка только X", "Привязка только Y")):
                row = self.rows[-1].copy()
                if xy is not None:
                    point = xy.copy()
                    point[axis] += .5 - self.origin[axis]
                    row.update(pred=point.tolist(), hit=bool(np.all(abs(point-target)<=(.055,.075))))
                self.comparison.setdefault(name, []).append(row)
            if xy is not None:
                delta_xy = xy-self.origin+.5
                self.rows[-1].update(pred=delta_xy.tolist(),hit=bool(
                    np.all(abs(delta_xy-target)<=(.055,.075))))
        if self.personal and self.task in (SCENARIOS[0],HEAD_TEST):
            model = self.profile["model"]
            extras = {}
            if self.task==SCENARIOS[0]:
                extras = controls(model,x)
                extras["Мой взгляд · фильтр"] = self.filtered
            if "head" in model:
                baseline = {k:v for k,v in model.items() if k!="head"}
                extras["Без поправки на поворот"] = predict(baseline,x) if x is not None else None
            for name,estimate in extras.items():
                extra_hit = estimate is not None and bool(np.all(np.abs(estimate-target)<=(.055,.075)))
                self.comparison.setdefault(name,[]).append(dict(
                    self.rows[-1],pred=None if estimate is None else estimate.tolist(),hit=extra_hit))

    def paintEvent(self, event):
        if self.index >= len(self.targets):
            return
        now = monotonic()
        if self.since is None:
            self.since = now
            self.fix = Fixation(now)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#344656" if self.personal else "#192432"))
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
            if self.zoom:
                xy = tuple(self.lens.onscreen(xy))
            self.painted.append((now, xy))
            hint = f"{self.task}   {self.index + 1}/{len(self.targets)}   "
            if self.anchoring:
                hint += "Смотрите в центр оранжевой точки"
            elif self.zoom:
                hint += f"Снова найдите точку  •  ×{self.lens.factor:g}"
            elif self.aligning and self.task==CAL:
                hint += CUES[max(0,self.index-self.turn_start+1)]+" • смотрите на точку"
            elif self.task==HEAD_TEST:
                hint += CUES[self.index]+" • смотрите на точку"
            elif self.task == CAL and self.mode == 2 and self.index >= 9:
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
                if self.task==HEAD_TEST or (self.aligning and self.task==CAL and self.index>=self.turn_start):
                    cue = CUES[self.index if self.task==HEAD_TEST else self.index-self.turn_start+1]
                    p.setPen(QColor("white"))
                    p.drawText(QRectF(0,xy[1]*h-70,w,36),Qt.AlignmentFlag.AlignCenter,cue)
                    p.drawText(QRectF(0,xy[1]*h+32,w,36),Qt.AlignmentFlag.AlignCenter,self.turn_tip)
                dot(xy, "#ffb34e" if self.anchoring else "#69e7cc", 14)
                dot(xy, "#192432", 6)
                dot(xy, "white", 2)
                if (self.task==CAL and not self.motion) or self.anchoring:
                    p.setPen(QPen(QColor("#bdfbec"),2))
                    span = self.fix.window[-1][0]-self.fix.window[0][0] if self.fix.window else 0
                    fraction = min(len(self.fix.window)/7,span/.72,1.)
                    p.drawArc(QRectF(xy[0]*w-19,xy[1]*h-19,38,38),90*16,-int(5760*fraction))
        p.setPen(QColor("white"))
        p.drawText(20, 30, hint)
        footer = "Esc — выход    " + ("Пробел — повтор    " if self.task == CAL else "")
        p.drawText(
            20,
            h - 18,
            footer + ("Недостаточно данных. Нажмите пробел" if self.retry else self.message),
        )
