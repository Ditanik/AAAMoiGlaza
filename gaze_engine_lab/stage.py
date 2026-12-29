"""Full-screen stimuli. Sampling uses capture time and the painted target history."""

from time import monotonic
from math import sin, cos
from PyQt6.QtCore import Qt, QPointF, QRectF, QEvent
from PyQt6.QtGui import QPainter, QColor, QPen, QPixmap
from PyQt6.QtWidgets import QWidget
import numpy as np
from .calibration import CHECK, GRID, EXTENDED, POSE, PATHS, Fixation, predict
from .runtime import Filter
from .personal import PERSONAL, ROUTE, TRAIN, controls, FINAL, FRESH
from .precision import ZOOM_TASK, ZOOM_POINTS, Focus, Lens, inside,RELATIVE,RELATIVE_POINTS
from .head import HEAD_TEST, TEST_POINT, CUES, pose_ok, mismatch
from . import seating

MODES = ["9 точек", "13 точек", "13 с изменением позы", "Движение · 6 проходов",ROUTE,seating.ROUTE]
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
FLIGHT_SECONDS = 0.72
RETRY_DELAY = 1.2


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
        self.style = owner.stimulus.currentIndex() if self.personal else 0
        self.seated = self.personal and MODES[mode] == seating.ROUTE and (
            task == CAL or (task == SCENARIOS[0] and profile is not None
                            and "seating" in profile["model"])
        )
        self.can_pause = self.personal and task == CAL and MODES[mode] in (ROUTE, seating.ROUTE)
        self.paused = False
        self.failures = 0
        self.show_raw = owner.show_raw.isChecked()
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
        self.live_offset = np.zeros(2)
        self.live_fix = None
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
            self.targets = (GRID, EXTENDED, POSE, PATHS, TRAIN, seating.TARGETS)[mode]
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
        if task==SCENARIOS[0] and profile and "edge_map" in profile["model"]:
            from .personal import EDGE_CHECK
            self.targets = EDGE_CHECK
            self.seated = False
        if self.seated and task != CAL:
            self.targets = seating.CHECK_TARGETS
            self.grace, self.duration = 2.4, 4.
        self.reset()

    def reset(self):
        self.since = None
        self.flight_start = None
        self.landing = None
        self.painted = []
        self.block = []
        self.retry = False
        self.retry_since = None
        self.retry_reason = ""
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
        elif self.task==LIVE and self.personal and not event.isAutoRepeat():
            if event.key()==Qt.Key.Key_Space:
                self.live_fix = Fixation(monotonic())
                self.update()
            elif event.key()==Qt.Key.Key_Backspace:
                self.live_fix = None
                self.live_offset[:] = 0
                self.filter = type(self.filter)()
        elif self.seated and self.task == CAL and event.key() == Qt.Key.Key_Backspace:
            if not event.isAutoRepeat():
                # Redo the current round without dropping previous rounds.
                self.index -= self.index % len(GRID)
                del self.groups[self.index:]
                self.paused = False
                self.failures = 0
                self.reset()
        elif self.can_pause and self.task == CAL and (event.key() == Qt.Key.Key_P or event.text().lower()=="з"):
            if not event.isAutoRepeat():
                self.paused = not self.paused
                self.failures = 0
                self.reset()
        elif (self.task == CAL or self.anchoring) and event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.failures = 0
                self.paused = False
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
            and (getattr(self, "since", None) is not None or getattr(self,"flight_start",None) is not None
                 or getattr(self,"paused",False))
        ):
            if self.can_pause and self.task == CAL:
                self.paused = True
                self.reset()
            else:
                self.close()

    def advance(self):
        self.failures = 0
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
        self.seated = self.seated and "seating" in profile["model"]
        if self.seated:
            self.grace, self.duration = 2.4, 4.
        self.targets = FINAL if self.full_head else FRESH if self.aligning else CHECK
        if "edge_map" in profile["model"]:
            from .personal import EDGE_CHECK
            self.targets = EDGE_CHECK
        if self.seated:
            self.targets = seating.CHECK_TARGETS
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

    def cue_text(self):
        if self.seated or (self.task == CAL and self.style and not self.motion and not self.aligning):
            return "Смотрите в центр шарика"
        if self.anchoring:
            return "Смотрите в центр оранжевой точки"
        return "Смотрите на точку"

    def _begin_retry(self, now):
        self.failures += 1
        self.retry = True
        self.retry_since = now
        reason = ""
        if now - self.last_frame > 0.55:
            reason = "Нет свежего кадра"
        elif self.message and not self.message.startswith("Сбор"):
            reason = self.message
        self.retry_reason = (reason + ". " if reason else "") + "Повторим. " + self.cue_text()
        if self.failures >= 3:
            self.retry_since = None
            self.retry_reason = (reason or "Проверьте свет и положение лица") + " • пробел — продолжить"
        self.message = self.retry_reason

    def near_text(self):
        if self.retry:
            return self.retry_reason or self.cue_text()
        message = self.message
        if message and not message.startswith("Сбор"):
            if message == "Смотрите в центр мишени":
                return self.cue_text()
            return message
        return self.cue_text()

    def tick(self, now):
        if self.settings != self.host.key():
            self.close()
            return
        if self.can_pause and self.task == CAL and self.isMinimized():
            return
        if not self.isVisible() or self.isMinimized():
            self.close()
            return
        if self.paused:
            return
        if now - self.last_frame > 0.55:
            self.raw = self.filtered = None
            if not self.retry:
                self.message = "Нет свежего кадра"
        if self.retry:
            if self.retry_since is not None and now - self.retry_since >= RETRY_DELAY:
                reason = self.retry_reason
                self.reset()
                if reason:
                    self.message = reason
                self.update()
            return
        if self.since is not None:
            dt = now - self.since
            if self.anchoring:
                if dt>10:
                    self._begin_retry(now)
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
                self._begin_retry(now)
            elif self.task == CAL and not self.motion and dt > 10:
                self._begin_retry(now)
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
        if not self.isVisible() or self.isMinimized():
            return
        # Fresh frames also arrive during a flight transition or an automatic
        # retry pause; keep the liveness clock current without collecting them.
        if s.t >= self.last_frame:
            self.last_frame = s.t
        if self.paused or self.retry or self.since is None or s.t < self.since:
            return
        dt = s.t - self.since
        if self.task==HEAD_TEST or (self.aligning and self.task==CAL):
            self.guide(s,dt)
            if self.wait_turn or self.since is None:
                return
        x = s.features if monotonic() - s.t < 0.5 else None
        if self.personal and x is not None and not np.isfinite(x).all():
            x = None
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
        if x is not None and self.seated and "seating" in self.profile["model"]:
            warning = mismatch(self.profile["model"],x)
            if warning:
                self.message = "За пределами измеренного диапазона" if self.seated else warning
                x = None
        if hasattr(self,"public_base"):
            from .transfer import predict as public_predict
            self.raw = public_predict(self.profile["model"]["transfer"],x) if x is not None else None
        else:
            self.raw = predict(self.profile["model"], x) if x is not None else None
        if self.raw is not None and not np.isfinite(self.raw).all():
            self.raw = None
            self.message = "Некорректный прогноз"
        if self.task==LIVE and self.personal:
            if self.live_fix is not None:
                group = self.live_fix.push(s.t,s.obs.features,self.raw)
                if group is not None:
                    self.live_offset = np.clip(.5-np.median(group,0),-.25,.25)
                    self.filter = type(self.filter)()
                    self.live_fix = None
            if self.raw is not None:
                self.raw = self.raw+self.live_offset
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
            if self.seated:
                self.rows[-1]["seat"] = seating.CHECK_POSES[self.index]
                self.rows[-1]["seat_ok"] = xy is not None and s.obs.features is not None
                base = {k:v for k,v in model.items() if k != "seating"}
                extras["Без поправки на смещение"] = predict(base,x) if x is not None else None
            if self.task==SCENARIOS[0]:
                if hasattr(self,"before_append"):
                    extras["До добавления посадки"] = predict(self.before_append,x) if x is not None else None
                if "edge_map" in model:
                    base = {k:v for k,v in model.items() if k!="edge_map"}
                    extras["Без уточнения краёв"] = predict(base,x) if x is not None else None
                extras.update(controls(model,x))
                extras["Мой взгляд · фильтр"] = self.filtered
                net = getattr(self.host,"net",None)
                if net is not None:
                    neural = net.predict(x) if x is not None else None
                    extras["Личная нейросеть"] = neural
                    extras["Мой взгляд + 25% сети"] = (
                        .75*self.raw+.25*neural if self.raw is not None and neural is not None else None)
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
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#102438" if self.personal else "#192432"))
        w, h = self.width(), self.height()
        if self.paused:
            p.setPen(QColor("white"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       f"Пауза  •  собрано {self.index} из {len(self.targets)}\nP — продолжить   Esc — отменить")
            return

        def show_near(text, px, py):
            """A short, readable prompt next to the ball without covering it."""
            if not text:
                return
            metrics = p.fontMetrics()
            max_width = max(120, min(560, w - 32))
            shown = metrics.elidedText(text, Qt.TextElideMode.ElideRight, max_width)
            tw = min(max_width, max(60, metrics.horizontalAdvance(shown)))
            th = metrics.height()
            left = min(max(px - tw / 2, 12), max(12, w - tw - 12))
            top = py + 30
            if top + th + 12 > h - 34:
                top = max(12, py - 30 - th - 12)
            rect = QRectF(left - 8, top - 4, tw + 16, th + 8)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(20, 30, 44, 190))
            p.drawRoundedRect(rect, 6, 6)
            p.setPen(QColor("white"))
            p.drawText(QRectF(left, top, tw, th), Qt.AlignmentFlag.AlignCenter, shown)

        if self.task == CAL and self.style and not self.motion and not self.aligning:
            from .stimulus import draw, TRAIL, BLOCKS, ball_position
            if self.flight_start is None:
                self.flight_start = now
            progress = min(1., (now - self.flight_start) / FLIGHT_SECONDS) if self.index else 1.
            previous = self.targets[max(0, self.index - 1)]
            style_kind = TRAIL if self.style == 1 else BLOCKS
            if progress < 1:
                draw(p, w, h, style_kind, previous, self.targets[self.index],
                     progress, self.index, len(self.targets))
                bx, by = ball_position(w, h, previous, self.targets[self.index],
                                       progress, style_kind)
                show_near("Следите за шариком", bx, by)
                p.end()
                return
            # Keep the landing perfectly still. Repainting only once directly
            # on a widget would erase all scenery on the next timer tick.
            if self.landing is None or self.landing.size()!=self.size():
                self.landing = QPixmap(self.size())
                self.landing.fill(QColor("#102438"))
                cached = QPainter(self.landing)
                try:
                    draw(cached,w,h,style_kind,previous,self.targets[self.index],
                         1.,self.index,len(self.targets))
                finally:
                    cached.end()
            p.drawPixmap(0,0,self.landing)
        # Only the first paint of the stationary target starts the 550 ms settling period.
        if self.since is None:
            self.since = now
            self.fix = Fixation(now)

        def dot(xy, color, r):
            if xy is None:
                return
            x, y = xy
            if self.task == LIVE:
                x,y = np.clip(xy,[r/w,r/h],[1-r/w,1-r/h])
            if 0 <= x <= 1 and 0 <= y <= 1:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(color))
                p.drawEllipse(QPointF(x * w, y * h), r, r)

        hint = ""
        if self.task == LIVE:
            hint = "Голубой — сглаженный" if self.smooth else "Оранжевый — исходный"
            if self.smooth and self.show_raw:
                hint += "   •   оранжевый — исходный"
            if self.personal:
                hint += "   •   Пробел — поправить центр   •   Backspace — сброс"
            if self.live_fix is not None:
                dot((.5,.5),"#ffb34e",14)
                show_near("Смотрите в центр • "+self.live_fix.message,w/2,h/2)
            elif self.raw is not None:
                if self.show_raw or not self.smooth:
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
            if self.seated:
                block = self.index//len(GRID) if self.task == CAL else seating.CHECK_POSES[self.index]
                cue = seating.CUES[block]
                hint += f"{cue} • смотрите в центр шарика"
                if self.task == CAL:
                    hint += f" • раунд {block+1}/{len(seating.CUES)}"
                if ((self.task != CAL and now-self.since < 1.65) or
                        (self.task == CAL and self.index % len(GRID) == 0 and not self.fix.window)):
                    p.setPen(QColor("white"))
                    center = np.clip(xy[0]*w,150,w-150)
                    p.drawText(QRectF(center-150,xy[1]*h-64,300,32), Qt.AlignmentFlag.AlignCenter, cue)
            elif self.anchoring:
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
                    if fraction == 1:  # seven samples can still fail the stability check
                        fraction = .9
                        p.setPen(QPen(QColor("#ffba70"),2))
                    p.drawArc(QRectF(xy[0]*w-19,xy[1]*h-19,38,38),90*16,-int(5760*fraction))
                if self.task == CAL and not self.motion and not self.aligning:
                    show_near(self.near_text(), xy[0]*w, xy[1]*h)
        p.setPen(QColor("white"))
        p.drawText(20, 30, hint)
        if self.task == CAL:
            p.fillRect(QRectF(0,0,w,4),QColor("#31445c"))
            p.fillRect(QRectF(0,0,w*self.index/len(self.targets),4),QColor("#65f5bf"))
        footer = "Esc — выход    " + ("Пробел — повтор    " if self.task == CAL else "")
        if self.can_pause and self.task == CAL:
            footer += "P — пауза    "
        if self.seated and self.task == CAL:
            footer += "Backspace — заново этот раунд    "
        p.drawText(
            20,
            h - 18,
            footer + ("Сбор приостановлен. Проверьте освещение и позу. Пробел — продолжить."
                      if self.retry and self.retry_since is None else
                      "Недостаточно данных. Пробел — повторить сейчас; иначе повтор автоматически"
                      if self.retry else self.message),
        )
