"""Полноэкранная диагностика виртуального указателя по направлению взгляда."""

from math import hypot, isfinite
from time import monotonic

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from .calibration import Fixation, predict
from .steering import Steering


SCENARIO = "Указатель по направлению"
ENDPOINT_NOTE = "Измеряется конечная позиция виртуального указателя, а не ошибка взгляда."
TARGETS = ((.24, .50), (.76, .50), (.50, .26), (.50, .74), (.23, .27), (.77, .73))
CENTER = (.5, .5)
TARGET_RADIUS = 70
ATTEMPT_LIMIT = 12.
DWELL_SECONDS = .45
DWELL_SAMPLES = 4
MAX_SAMPLE_AGE = .19
FRESH_FOR = .30


class Pilot(QWidget):
    def __init__(self, owner, profile):
        super().__init__(owner, Qt.WindowType.Window)
        self.owner = owner
        self.settings = owner.key()
        self.screen_px = tuple(self.settings["screen"])
        self.model = profile["model"]
        self.vertical = None
        self.center_y = ()
        self.vertical_note = ""
        self.tune_y = getattr(owner,"tune_y",None)
        self.radius = owner.hold_radius.value() if hasattr(owner,"hold_radius") else 0
        self.setWindowTitle(SCENARIO)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.started = self.attempt_since = self.fix = None
        self.last_frame = self.last_valid = None
        self.steering = self.origin = None
        self.capturing_center = True
        self.lost = self.closed = False
        self.recovery_since = None
        self.motion_frames = dict(up=0,down=0,missing=0,total=0)
        self.rows = []
        self.endpoint_available = False
        self.reset_dwell()

    def reset_dwell(self):
        self.dwell_since = None
        self.dwell_samples = 0

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
        elif self.vertical is not None and event.key() in (Qt.Key.Key_Return,Qt.Key.Key_Enter):
            self.skip_vertical()
        elif event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.vertical = None
                if self.steering is not None:
                    self.steering.recenter(self.origin)
                self.fix = self.last_valid = None
                self.capturing_center, self.lost = True, False
                self.reset_dwell()
                self.update()
        else:
            super().keyPressEvent(event)

    def start_vertical(self, steering):
        steering.hold_radius = self.radius
        self.vertical_note = ""
        if self.tune_y is None or not self.tune_y.isChecked():
            return
        self.vertical = steering
        steering.vertical_gains = (1.,1.)
        self.v_samples = [[],[]]
        self.v_step = 0
        self.v_since = None
        self.v_last = -1.
        self.update()

    def skip_vertical(self):
        self.vertical = None
        self.last_valid = monotonic()
        self.lost = False
        self.update()

    def collect_vertical(self, sample):
        if self.vertical is None:
            return False
        now = monotonic()
        if self.v_since is None or sample.t <= self.v_last or sample.t < self.v_since+.45:
            return True
        if not 0 <= now-sample.t < MAX_SAMPLE_AGE or sample.features is None or sample.obs.features is None:
            return True
        if not np.isfinite(sample.features).all() or not np.isfinite(sample.obs.features).all():
            return True
        self.v_last = sample.t
        value = predict(self.model,sample.features)[1]
        if not np.isfinite(value):
            return True
        group = self.v_samples[self.v_step]
        group.append(value)
        if len(group)>=5 and sample.t-self.v_since >= 1.05:
            self.v_step += 1
            self.v_since = None
            if self.v_step == 2:
                self.vertical.tune_vertical(*self.v_samples,self.center_y)
                self.vertical_note = "Вверх ×%.2f   Вниз ×%.2f" % self.vertical.vertical_gains
                self.skip_vertical()
            self.update()
        return True

    def paint_vertical(self,p):
        if self.vertical is None:
            return False
        now = monotonic()
        if self.v_since is None:
            self.v_since = now
        if now-self.v_since > 5:
            self.vertical_note = "Мало кадров для настройки • пробел — повтор"
            self.skip_vertical()
            return True
        w,h = self.width(),self.height()
        y = (.22,.78)[self.v_step]*h
        p.setPen(QColor("white"))
        p.drawText(20,32,"Настройка вертикали  •  Смотрите на оранжевую точку  •  Enter — пропустить  •  Esc — выход")
        p.setPen(QPen(QColor("#ffb34e"),3))
        p.drawEllipse(QPointF(w/2,y),18.,18.)
        p.setBrush(QColor("white"))
        p.drawEllipse(QPointF(w/2,y),4.,4.)
        if not self.v_step:
            p.drawText(20,h-24,"1/2   Вверх")
        else:
            p.drawText(20,h-24,"2/2   Вниз")
        return True

    def closeEvent(self, event):
        self.closed = True
        if self.owner.stage is self:
            self.owner.stage = None
        super().closeEvent(event)

    def event(self, event):
        if event.type() == QEvent.Type.WindowDeactivate and self.isVisible():
            self.close()
        return super().event(event)

    def inside(self, point):
        return hypot(*((point - np.asarray(TARGETS[len(self.rows)])) * self.screen_px)) <= TARGET_RADIUS

    def check_loss(self, now):
        if self.last_valid is not None and not self.lost and now - self.last_valid >= FRESH_FOR:
            self.lost = True
            self.recovery_since = None
            self.steering.recenter(self.origin)
            self.reset_dwell()

    def expire(self, now):
        if self.attempt_since is None:
            return False
        deadline = self.attempt_since + ATTEMPT_LIMIT
        if now >= deadline:
            if not (self.capturing_center or self.lost):
                self.steering.tick(deadline)
            self.check_loss(now)
            self.finish_attempt(deadline, hit=False, now=now)
            return True
        return False

    def tick(self, now):
        if self.closed:
            return
        if not self.isVisible() or self.isMinimized() or self.owner.key() != self.settings:
            self.close()
            return
        if self.vertical is not None:
            self.update()
            return
        if self.expire(now):
            return
        self.check_loss(now)
        if self.steering is not None and not (self.capturing_center or self.lost):
            point = self.steering.tick(now)
            if self.attempt_since is not None and not self.inside(point):
                self.reset_dwell()
        self.update()

    def consume(self, sample):
        if self.closed or not self.isVisible() or self.isMinimized() or self.started is None:
            return
        if self.owner.key() != self.settings:
            self.close()
            return
        now = monotonic()
        if self.collect_vertical(sample):
            return
        if self.expire(now):
            return
        self.check_loss(now)
        t = sample.t
        if not isfinite(t) or not self.started <= t <= now or (
            self.last_frame is not None and t <= self.last_frame
        ):
            return
        if self.last_frame is not None and t-self.last_frame >= MAX_SAMPLE_AGE:
            self.recovery_since = None
        self.last_frame = t
        geometry = sample.obs.features
        raw = None
        if (
            now - t < MAX_SAMPLE_AGE and sample.features is not None and geometry is not None
            and np.isfinite(geometry).all() and np.isfinite(sample.features).all()
        ):
            prediction = np.asarray(predict(self.model, sample.features), dtype=float)
            if prediction.shape == (2,) and np.isfinite(prediction).all():
                raw = prediction

        if self.lost:
            # Only the virtual exercise resumes here. The steering filter
            # independently confirms motion on subsequent fresh frames.
            if raw is None:
                self.recovery_since = None
            elif self.recovery_since is None:
                self.recovery_since = t
            elif t-self.recovery_since >= .16:
                self.lost = False
                self.last_valid = t
                self.recovery_since = None
            self.update()
            return
        if self.capturing_center:
            if self.fix is not None:
                group = self.fix.push(t, geometry, raw)
                if group is not None and len(group) >= 7:
                    self.origin = tuple(np.median(group, axis=0))
                    self.center_y = group[:,1].copy()
                    if self.steering is None:
                        options = {"speed":self.owner.speed.value()/100} if hasattr(self.owner,"speed") else {}
                        self.steering = Steering(screen=self.screen_px, origin=self.origin, start=CENTER,**options)
                    else:
                        self.steering.recenter(self.origin)
                    self.capturing_center = False
                    self.last_valid = t
                    if self.attempt_since is None:
                        self.start_vertical(self.steering)
        elif self.attempt_since is not None and t >= self.attempt_since:
            if t - self.last_valid >= MAX_SAMPLE_AGE:
                self.reset_dwell()
            point = self.steering.update(t, raw)
            self.motion_frames["total"] += 1
            velocity = getattr(self.steering,"velocity",(0,0))[1]
            if raw is None:
                self.motion_frames["missing"] += 1
            elif velocity:
                self.motion_frames["down" if velocity>0 else "up"] += 1
            if raw is not None:
                self.last_valid = t
                self.endpoint_available = True
            if raw is None or not self.inside(point):
                self.reset_dwell()
            else:
                if self.dwell_since is None:
                    self.dwell_since = t
                self.dwell_samples += 1
                if self.dwell_samples >= DWELL_SAMPLES and t >= self.dwell_since + DWELL_SECONDS:
                    self.finish_attempt(t, hit=True, now=now)
                    return
        self.update()

    def finish_attempt(self, t, *, hit, now):
        trial = len(self.rows)
        endpoint = self.steering.position.tolist() if self.endpoint_available else None
        self.rows.append(dict(
            target=list(TARGETS[trial]), pred=endpoint, hit=hit, trial=trial,
            t=t - self.started, elapsed_s=t - self.attempt_since,
            motion_frames=self.motion_frames.copy(),
        ))
        self.motion_frames = dict(up=0,down=0,missing=0,total=0)
        self.attempt_since = None
        self.endpoint_available = False
        self.reset_dwell()
        if len(self.rows) < len(TARGETS):
            self.update()
            return
        rows = self.rows
        meta = dict(
            self.settings, unit="attempt", scenario=SCENARIO, endpoint_note=ENDPOINT_NOTE,
            selection_accuracy=sum(row["hit"] for row in rows) / len(TARGETS),
            wall_s=now - self.started, expected_trials=len(TARGETS),
            valid_trials=sum(row["pred"] is not None for row in rows),
            captured=len(TARGETS), duration_s=None, omit_angle=True,
            radius_px=TARGET_RADIUS, dwell_s=DWELL_SECONDS, timeout_s=ATTEMPT_LIMIT,
            vertical_gains=list(getattr(self.steering,"vertical_gains",(1.,1.))),
            hold_radius_px=self.radius,
            speed_percent=self.owner.speed.value() if hasattr(self.owner,"speed") else 100,
        )
        owner = self.owner
        self.close()
        owner.pilot_done(meta, rows)

    def paintEvent(self, event):
        if self.closed:
            return
        now = monotonic()
        if self.started is None:
            self.started = now
        if self.capturing_center and self.fix is None:
            self.fix = Fixation(now)
        if not (self.capturing_center or self.lost or self.vertical is not None) and self.attempt_since is None:
            self.attempt_since = now

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#192432"))
        if self.paint_vertical(p):
            return
        w, h = self.width(), self.height()
        center = QPointF(w / 2, h / 2)

        def point(xy):
            return QPointF(xy[0] * w, xy[1] * h)

        def text(y, string):
            p.setPen(QColor("white"))
            p.drawText(20, y, string)

        p.setPen(QPen(QColor("#93a8bf"), 2, Qt.PenStyle.DashLine))
        p.setBrush(QColor("#253a51"))
        p.drawEllipse(center, 24., 24.)
        p.setPen(QColor("#becbdd"))
        for dx, dy, arrow in ((-48, 0, "←"), (48, 0, "→"), (0, -48, "↑"), (0, 48, "↓")):
            p.drawText(QRectF(center.x() + dx - 14, center.y() + dy - 14, 28, 28),
                       Qt.AlignmentFlag.AlignCenter, arrow)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ffb34e"))
        p.drawEllipse(center, 4., 4.)

        hits = sum(row["hit"] for row in self.rows)
        text(27, f"{SCENARIO}  •  Цель {len(self.rows) + 1}/{len(TARGETS)}  •  Попаданий: {hits}")
        text(50, "Смотрите на цель, затем на голубой указатель для остановки." if self.radius else
             "Смотрите влево, вправо, вверх или вниз от центра — указатель движется. В центр — тормозит.")
        text(73, "Подведите голубой указатель к зелёной цели и удержите его внутри круга.")
        text(h - 40, ENDPOINT_NOTE)
        if self.attempt_since is not None:
            target = point(TARGETS[len(self.rows)])
            rx = TARGET_RADIUS * w / self.screen_px[0]
            ry = TARGET_RADIUS * h / self.screen_px[1]
            ring = QRectF(target.x() - rx, target.y() - ry, 2 * rx, 2 * ry)
            p.setPen(QPen(QColor("#69e7cc"), 2))
            p.setBrush(QColor("#25463f"))
            p.drawEllipse(ring)
            if self.dwell_since is not None:
                fraction = min((self.last_valid - self.dwell_since) / DWELL_SECONDS,
                               self.dwell_samples / DWELL_SAMPLES, 1.)
                p.setPen(QPen(QColor("white"), 4))
                p.drawArc(ring, 90 * 16, -int(5760 * fraction))
            text(96, f"Осталось: {max(0., ATTEMPT_LIMIT - (now - self.attempt_since)):.1f} с")
        if self.steering is not None and not self.capturing_center:
            p.setPen(QPen(QColor("#172334"), 2))
            p.setBrush(QColor("#49ddff" if not self.lost else "#94a4b7"))
            p.drawEllipse(point(self.steering.position), 8., 8.)
        if self.lost:
            status = "Жду свежие кадры глаз • продолжение автоматически"
        elif self.capturing_center:
            status = f"Смотрите на оранжевую точку  •  {self.fix.message}"
        else:
            status = "Удержание" if self.radius and self.steering.state=="Центр" else self.steering.state
            if self.vertical_note:
                status += " • "+self.vertical_note
        text(h - 17, f"Esc — отмена  •  Пробел — заново задать центр  •  {status}")
