"""Free directional practice and explicit, time-limited desktop trial."""
from time import monotonic

import numpy as np
from PyQt6.QtCore import Qt, QPointF
from PyQt6.QtGui import QPainter, QColor, QPen

from .blink import Blink
from .calibration import Fixation, predict
from .head import direction_mismatch
from .pilot import Pilot, CENTER, MAX_SAMPLE_AGE
from .steering import Steering


# Lid opening is compared with the calibrated center opening. Looking down
# naturally lowers the upper lids, so the downward gate is relaxed, but never
# below the closed-eye boundary used by Blink (~0.48).
_OPEN = 0.68
_DOWN_OPEN = 0.50
_DOWN_ARM = 0.02


class Drive:
    def __init__(self, model, screen, center, speed, duration):
        self.model, self.screen = model, screen
        self.origin, self.baseline = center[:2], center[2:4]
        self.center_pose = center[4:10] if len(center)==10 else None
        self.speed, self.duration = speed, duration

    def start(self, position):
        gains = getattr(getattr(self, "steer", None), "vertical_gains", None)
        radius = getattr(getattr(self,"steer",None),"hold_radius",0)
        self.steer = Steering(self.screen, self.origin, position, speed=self.speed)
        self.steer.hold_radius = radius
        if gains is not None:
            self.steer.vertical_gains = tuple(gains)
        self.blink = Blink(self.duration)
        self.last_valid = self.last = monotonic()
        self.pending = None
        self.ready = False
        self.downward = False
        self.reason = ""

    def consume(self, sample):
        t = sample.t
        now = monotonic()
        if not self.last < t <= now:
            return
        self.last = t
        ratio = None
        raw = None
        self.reason = "Нет свежего кадра"
        if sample.aperture is not None and now-t < MAX_SAMPLE_AGE:
            ratio = np.asarray(sample.aperture,float) / self.baseline
            geometry = sample.obs.features
            warning = direction_mismatch(self.model,geometry,self.center_pose)
            self.reason = warning or getattr(sample.obs,"message","") or "Глаза не видны"
            if (sample.features is not None and geometry is not None
                    and np.isfinite(geometry).all() and np.isfinite(sample.features).all() and not warning):
                candidate = np.asarray(predict(self.model, sample.features), dtype=float)
                if candidate.shape == (2,) and np.isfinite(candidate).all():
                    dy = candidate[1]-self.origin[1]
                    lowered = dy > _DOWN_ARM or (self.downward and abs(dy)<=_DOWN_ARM
                                                  and abs(candidate[0]-self.origin[0])<.055)
                    self.reason = "Глаза прикрыты"
                    if np.isfinite(ratio).all() and min(ratio) >= (_DOWN_OPEN if lowered else _OPEN):
                        raw = candidate
                        self.reason = ""
                        self.downward = dy > _DOWN_ARM or (lowered and min(ratio)<_OPEN)
        if raw is None:
            self.downward = False
        self.steer.update(t, raw)
        self.ready = self.steer.state == "Центр"
        if self.steer.state != "Нет взгляда":
            self.last_valid = t
        blink_ratio = ratio
        if ratio is not None and (not np.isfinite(ratio).all() or
                                  (max(ratio) >= .48 and min(ratio) < _OPEN)):
            # Partial opening can brake motion, but cannot arm or confirm a click.
            blink_ratio = None
        if not self.ready or blink_ratio is None or min(blink_ratio)<_OPEN:
            self.pending = None
        if self.blink.update(t, blink_ratio, self.ready):
            self.pending = t

    def take_click(self, now):
        t, self.pending = self.pending, None
        return t is not None and 0 <= now-t < MAX_SAMPLE_AGE and self.ready

    def tick(self, now):
        point = self.steer.tick(now)
        self.status = self.steer.state
        self.ready = self.status == "Центр"
        self.moving = self.status == "Движение"
        return point


class Practice(Pilot):
    targets = ((.24,.5),(.76,.5),(.5,.26),(.5,.74))

    def __init__(self, owner, profile, speed, duration):
        super().__init__(owner, profile)
        self.speed, self.duration = speed, duration
        self.reset()

    def reset(self):
        self.drive = self.fix = self.hold = None
        self.vertical = None
        self.hits = self.clicks = 0
        self.flash = 0

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_F8):
            self.close()
        elif event.key() == Qt.Key.Key_Space:
            self.vertical = None
            self.reset()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.vertical is not None:
            self.skip_vertical()
        elif (event.key() == Qt.Key.Key_F6 and self.hits == len(self.targets)
              and self.drive.ready and monotonic()-self.drive.last_valid < MAX_SAMPLE_AGE):
            owner = self.owner
            self.close()
            owner.trial(self.drive)

    def consume(self, sample):
        if self.closed or self.fix is None:
            return
        if self.drive:
            if self.collect_vertical(sample):
                return
            self.drive.consume(sample)
            return
        g = sample.obs.features
        values = None
        if (sample.features is not None and g is not None and sample.aperture is not None
                and min(sample.aperture) > .10 and monotonic()-sample.t < MAX_SAMPLE_AGE
                and np.isfinite(g).all() and np.isfinite(sample.features).all()
                and not direction_mismatch(self.model,g)):
            values = np.r_[predict(self.model,sample.features), sample.aperture, g[4:10]]
        group = self.fix.push(sample.t, g, values)
        if group is not None and len(group) >= 7:
            self.center_y = group[:,1].copy()
            self.drive = Drive(self.model,self.screen_px,np.median(group,axis=0),
                               self.speed,self.duration)
            self.drive.start(CENTER)
            self.start_vertical(self.drive.steer)

    def tick(self, now):
        if self.closed:
            return
        if not self.isVisible() or self.isMinimized() or self.owner.key()!=self.settings:
            self.close()
            return
        if self.vertical is not None:
            self.update()
            return
        if self.drive:
            pos = self.drive.tick(now)
            click = self.drive.take_click(now)
            if click:
                self.clicks += 1
                self.flash = now+.45
            if self.hits < len(self.targets):
                distance = np.linalg.norm((pos-self.targets[self.hits])*self.screen_px)
                if distance > 70 or not self.drive.ready:
                    self.hold = None
                elif self.hold is None:
                    self.hold = now
                if distance <= 70 and (click if self.duration else
                                      self.hold is not None and now-self.hold >= .55):
                    self.hits += 1
                    self.hold = None
                elif click:
                    self.hits = 0
            elif click:
                self.hits = 0
        self.update()

    def paintEvent(self, event):
        now = monotonic()
        if self.fix is None:
            self.fix = Fixation(now)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#192432"))
        if self.paint_vertical(p):
            return
        w,h = self.width(),self.height()
        def dot(xy, radius, color):
            p.setPen(QPen(QColor(color), 2))
            p.setBrush(QColor(color+"44"))
            p.drawEllipse(QPointF(w*xy[0],h*xy[1]),radius*w/self.screen_px[0],radius*h/self.screen_px[1])
        dot(CENTER, 19, "#ffb34e")
        status = "Смотрите в центр с обычными, расслабленными глазами • " + self.fix.message
        if self.drive:
            if self.hits < len(self.targets):
                dot(self.targets[self.hits],70,"#69e7cc")
            dot(self.drive.steer.position,12,"#ffffff" if now<self.flash else "#49ddff")
            status = self.drive.steer.state
            if self.radius and status=="Центр":
                status = "Удержание"
            if status == "Нет взгляда" and self.drive.reason:
                status = self.drive.reason
            elif self.vertical_note:
                status += " • "+self.vertical_note
            if self.hits == len(self.targets):
                status += " • Остановитесь и нажмите F6 для пробы Windows (60 с)"
        p.setPen(QColor("white"))
        action = (f"Закройте оба глаза на {self.duration+.2:.1f} с и откройте в центре"
                  if self.duration else "Удержите указатель в круге 0,55 с")
        p.drawText(20,30,f"Тренировка • {self.hits}/4 • ЛКМ: {self.clicks} • {status}")
        cue = "Смотрите на цель, затем на указатель для остановки. " if self.radius else "В сторону — движение, в центр — остановка. "
        p.drawText(20,58,cue + (action.replace("в центре","на указателе") if self.radius else action) + ".")
        p.drawText(20,h-22,"Пробел — заново задать центр  •  Esc / F8 — выход  •  До подтверждения мышь Windows выключена")
