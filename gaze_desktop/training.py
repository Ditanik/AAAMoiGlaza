import math
import random
import time
import uuid

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from .benchmark import algorithms
from .models import Point, evaluate


GAMES = {
    "firefly": ("Светлячок", "Удерживай взгляд на светлячке, пока он не вспыхнет."),
    "comet": ("Комета", "Сопровождай комету взглядом. Кольцо показывает её текущую цель."),
    "water": ("Вода / Акула", "Собирай пузырьки и отводи взгляд от движущейся акулы."),
    "arkanoid": ("Арканоид", "Перемещай платформу взглядом по горизонтали, отбивай шарик и разбивай блоки."),
    "guess": ("Угадайка", "Посмотри на букву, которую просит найти задание."),
}


class Exercise(QWidget):
    finished = pyqtSignal(dict)

    def __init__(self, mode, parent=None, *, clock=time.monotonic):
        super().__init__(parent)
        self.mode = mode
        self.clock = clock
        self.rng = random.Random()
        self.started = self.last_tick = self.clock()
        self.last_observation = -math.inf
        self.last_gaze_timestamp = -math.inf
        self.gaze = None
        self.valid_time = self.near_time = self.offset_sum = 0.0
        self.score = self.misses = 0
        self.hold = 0.0
        self.hazard_hold = 0.0
        self.target = self.new_target()
        self.letters = self.new_letters()
        self.ball = (.50, .72)
        self.velocity = (.33, -.44)
        self.paddle = .50
        self.blocks = {(col, row) for col in range(7) for row in range(3)}
        self.timer = QTimer(self, interval=16)
        self.timer.timeout.connect(self.step)
        self.timer.start()
        self.setMouseTracking(True)
        self.use_mouse = False

    def new_target(self):
        return (self.rng.uniform(.19, .81), self.rng.uniform(.29, .78))

    def new_letters(self):
        return self.rng.sample(list("ЕИНСТРОЛАКМВДПГУ"), 4)

    def point(self, x, y):
        return QPointF(x * self.width(), y * self.height())

    def observe(self, local_position, timestamp):
        self.last_observation = timestamp
        if local_position is None:
            self.gaze = None
            return
        x, y = local_position
        self.gaze = (x / max(1, self.width()), y / max(1, self.height()))
        self.last_gaze_timestamp = timestamp

    def mouseMoveEvent(self, event):
        if self.use_mouse:
            position = event.position()
            self.observe((position.x(), position.y()), self.clock())

    def step(self):
        now = self.clock()
        elapsed = now - self.started
        dt = min(now - self.last_tick, .08)
        self.last_tick = now
        gaze = self.gaze if now - self.last_gaze_timestamp < .20 else None
        if elapsed >= 35 or (self.mode == "arkanoid" and (not self.blocks or self.misses >= 5)):
            self.timer.stop()
            self.finished.emit({
                "mode": self.mode, "source": "mouse" if self.use_mouse else "camera",
                "score": self.score, "misses": self.misses,
                "valid_seconds": round(self.valid_time, 2),
                "inside_seconds": round(self.near_time, 2),
                "mean_error_px": round(self.offset_sum / self.valid_time, 1)
                if self.valid_time and self.mode != "arkanoid" else None,
            })
            return
        if self.mode == "comet":
            self.target = (.50 + .31 * math.sin(elapsed * .82), .56 + .23 * math.sin(elapsed * 1.24))
        if self.mode == "guess":
            letter_index = self.score % 4
            self.target = (.23 + .18 * letter_index, .55)
        if gaze:
            self.valid_time += dt
        if self.mode == "arkanoid":
            self.step_ball(gaze, dt)
        else:
            self.step_target(gaze, dt, elapsed)
        self.update()

    def step_target(self, gaze, dt, elapsed):
        if gaze is None:
            self.hold = 0.0
            self.hazard_hold = 0.0
            return
        distance = math.hypot((gaze[0] - self.target[0]) * self.width(),
                              (gaze[1] - self.target[1]) * self.height())
        self.offset_sum += distance * dt
        radius = min(self.width(), self.height()) * .085
        shark = (.50 + .36 * math.sin(elapsed * 1.32), .70)
        if self.mode == "water" and math.dist(gaze, shark) < .075:
            self.hazard_hold += dt
            if self.hazard_hold - dt < .24 <= self.hazard_hold:
                self.misses += 1
                self.score = max(0, self.score - 1)
            self.hold = 0.0
            return
        self.hazard_hold = 0.0
        if distance >= radius:
            self.hold = 0.0
            return
        self.near_time += dt
        self.hold += dt
        if self.hold < .40:
            return
        self.score += 1
        self.hold = 0.0
        if self.mode != "comet":
            self.target = self.new_target()
            self.letters = self.new_letters()

    def step_ball(self, gaze, dt):
        if gaze:
            desired = min(.90, max(.10, gaze[0]))
            self.paddle += (desired - self.paddle) * min(1.0, dt * 13)
        x, y = self.ball
        vx, vy = self.velocity
        next_x, next_y = x + vx*dt, y + vy*dt
        if next_x < .025 or next_x > .975:
            vx = -vx
            next_x = min(.975, max(.025, next_x))
        if next_y < .16:
            vy = abs(vy)
            next_y = .16
        for col, row in self.blocks:
            bx, by = .13 + .11 * col, .23 + .066 * row
            if bx - .012 <= next_x <= bx + .112 and by - .012 <= next_y <= by + .057:
                self.blocks.remove((col, row))
                self.score += 1
                vy = -vy
                break
        if vy > 0 and y <= .855 <= next_y and abs(next_x - self.paddle) < .12:
            next_y, vy = .855, -abs(vy)
            vx = min(.58, max(-.58, vx + (next_x - self.paddle) * 1.5))
            self.near_time += dt
        if next_y > .94:
            self.misses += 1
            next_x, next_y, vy = (.50, .72, -.44)
        self.ball, self.velocity = (next_x, next_y), (vx, vy)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#101c29") if self.mode != "water" else QColor("#0a2941"))
        p.setPen(QColor("#eaf3f3"))
        p.setFont(QFont("Segoe UI", 19, QFont.Weight.DemiBold))
        p.drawText(28, 44, GAMES[self.mode][0])
        p.setFont(QFont("Segoe UI", 12))
        p.drawText(28, 74, GAMES[self.mode][1])
        controls = "Мышь" if self.use_mouse else "Взгляд"
        p.drawText(28, 102, f"{controls}   ·   Очки {self.score}   ·   Осталось {max(0, 35 - int(self.clock()-self.started))} с")
        if self.mode == "arkanoid":
            self.paint_arkanoid(p)
        elif self.mode == "guess":
            self.paint_guess(p)
        else:
            self.paint_target(p)
        if self.gaze and self.clock() - self.last_gaze_timestamp < .20:
            p.setPen(QPen(QColor("#f5fbfb"), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(self.point(*self.gaze), 5, 5)

    def paint_arkanoid(self, p):
        p.setPen(Qt.PenStyle.NoPen)
        for col, row in self.blocks:
            p.setBrush(QColor(("#b9dbe3", "#88b8df", "#e7b08d")[row]))
            p.drawRoundedRect(QRectF(self.point(.13 + .11 * col, .23 + .066 * row),
                                    self.point(.23 + .11 * col, .275 + .066 * row)), 5, 5)
        p.setBrush(QColor("#a1dfca"))
        p.drawRoundedRect(QRectF(self.point(self.paddle - .103, .87),
                                self.point(self.paddle + .103, .897)), 7, 7)
        p.setBrush(QColor("#fff6dd"))
        p.drawEllipse(self.point(*self.ball), 9, 9)

    def paint_guess(self, p):
        p.setFont(QFont("Segoe UI", 25, QFont.Weight.DemiBold))
        p.drawText(QRectF(0, self.height() * .30, self.width(), 50), Qt.AlignmentFlag.AlignCenter,
                   f"Найди букву  {self.letters[self.score % 4]}")
        for i, letter in enumerate(self.letters):
            anchor = self.point(.23 + .18 * i, .55)
            rect = QRectF(anchor.x() - 34, anchor.y() - 34, 68, 68)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#263f53"))
            p.drawRoundedRect(rect, 14, 14)
            p.setPen(QColor("#f2f7f5"))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, letter)

    def paint_target(self, p):
        center = self.point(*self.target)
        if self.mode == "water":
            shark = self.point(.50 + .36 * math.sin((self.clock() - self.started) * 1.32), .70)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#63849d"))
            p.drawEllipse(shark, 42, 13)
            p.drawPolygon(shark + QPointF(-17, 0), shark + QPointF(0, -31), shark + QPointF(21, 0))
        p.setPen(QPen(QColor("#79d5bb"), 2))
        p.setBrush(QColor("#233f4d"))
        p.drawEllipse(center, 28, 28)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#b9f4d5"))
        p.drawEllipse(center, 10, 10)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#f7ca91"), 4))
        p.drawArc(QRectF(center.x()-34, center.y()-34, 68, 68), 90*16, int(-360*16*self.hold/.40))


ACCURACY_TARGETS = ((.18, .18), (.78, .21), (.60, .40), (.37, .62), (.19, .80), (.81, .78))


class AccuracyRun:
    """Two independent test blocks; invalid windows are shown in coverage."""
    def __init__(self, profile, size, now):
        self.profile = profile
        self.size = size
        self.index = 0
        self.pose = "normal"
        self.waiting = False
        self.points = []
        self.frames = []
        self.started = now
        self.session = str(uuid.uuid4())
        self.missing = {"normal": 0, "head_shift": 0}
        self.done = False
        bounds = getattr(profile, "keyboard_bounds", None)
        key_size = getattr(profile, "keyboard_key_size", None)
        self.hit_box = tuple(dimension / 2 for dimension in key_size) if key_size else (.045, .055)
        self.targets = tuple((bounds[0]+x*bounds[2], bounds[1]+y*bounds[3]) for x, y in ACCURACY_TARGETS) if bounds else ACCURACY_TARGETS

    @property
    def target(self):
        return None if self.done or self.waiting else self.targets[self.index]

    def advance_pose(self, now):
        self.pose = "head_shift"
        self.waiting = False
        self.index = 0
        self.started = now

    def consume(self, observation):
        timestamp = observation.timestamp
        if self.target and timestamp - self.started >= .68 and observation.features is not None and observation.quality >= .58:
            self.frames.append((timestamp, observation.features))

    def progress(self, now):
        return min(1.0, max(0.0, (now - self.started - .68) / .95))

    def tick(self, now):
        elapsed = now - self.started
        if not self.target or elapsed < 1.63:
            return
        enough = len(self.frames) >= 6 and self.frames[-1][0] - self.frames[0][0] >= .55
        if not enough and elapsed < 2.8:
            return
        if enough:
            self.points.append(Point(self.target, np.asarray([row for _, row in self.frames]),
                                     f"{self.session}-{self.pose}-{self.index}", self.session, self.pose))
        else:
            self.missing[self.pose] += 1
        self.frames.clear()
        self.index += 1
        self.started = now
        if self.index == len(self.targets):
            if self.pose == "normal":
                self.waiting = True
            else:
                self.done = True

    def report(self):
        blocks = {pose: [p for p in self.points if p.pose == pose] for pose in self.missing}
        measured = {
            pose: evaluate(self.profile.model, points, self.size, hit_box=self.hit_box)
            for pose, points in blocks.items() if points
        }
        pose_change = None
        if all(blocks.values()):
            normal, shifted = [np.median([point.median for point in blocks[pose]], axis=0)
                               for pose in ("normal", "head_shift")]
            difference = shifted - normal
            pose_change = {
                "yaw_deg_delta": round(math.degrees(difference[4]), 1),
                "pitch_deg_delta": round(math.degrees(difference[5]), 1),
                "roll_deg_delta": round(math.degrees(difference[6]), 1),
                "face_x_fraction_delta": round(float(difference[7]), 3),
                "face_y_fraction_delta": round(float(difference[8]), 3),
                "face_scale_relative_delta": round(float(difference[9] / max(normal[9], .001)), 3),
            }
        return {
            "source": "camera",
            "coverage": {pose: len(self.targets) - missed for pose, missed in self.missing.items()},
            "expected_per_pose": len(self.targets),
            "active_model": measured,
            "observed_pose_change": pose_change,
            "algorithms": algorithms(self.profile.training, self.points, self.size, hit_box=self.hit_box) if self.points else {},
        }
