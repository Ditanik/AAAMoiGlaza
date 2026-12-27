import math
import random
import time
import uuid

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QShortcut
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from .benchmark import algorithms
from .calibration import stable_fixation_frames
from .models import Point, evaluate


GAMES = {
    "firefly": ("Светлячок", "Удерживай взгляд на светлячке, пока он не вспыхнет."),
    "comet": ("Комета", "Сопровождай комету взглядом. Кольцо показывает её текущую цель."),
    "water": ("Вода / Акула", "Собирай пузырьки и отводи взгляд от движущейся акулы."),
    "arkanoid": ("Арканоид", "Перемещай платформу взглядом по горизонтали, отбивай шарик и разбивай блоки."),
    "guess": ("Угадайка", "Посмотри на букву, которую просит найти задание."),
}

_TARGET_GRID = tuple((x, y) for y in (.27, .49, .76) for x in (.16, .50, .84))
_LABEL_ROUTE = ((.24, .28), (.76, .72), (.76, .28), (.24, .72), (.50, .32), (.50, .70))
_TRACKING_GAP = .24
_ROUND_SECONDS = 35.
_HOLD_SECONDS = .42


class Exercise(QWidget):
    finished = pyqtSignal(dict)
    exit_requested = pyqtSignal()

    def __init__(self, mode, parent=None, *, clock=time.monotonic, seed=None):
        super().__init__(parent)
        if mode not in GAMES:
            raise ValueError(f"Unknown exercise: {mode}")
        self.mode = mode
        self.clock = clock
        self.rng = random.Random(seed)
        self._use_mouse = False
        self._closed = False
        self._session = str(uuid.uuid4())
        self._fixations = []
        self.timer = QTimer(self, interval=16)
        self.timer.timeout.connect(self.step)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._build_controls()
        self.restart()

    def _build_controls(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 12, 26, 16)
        layout.addStretch()
        toolbar = QHBoxLayout()
        self.pause_button = QPushButton("Пауза · Пробел")
        self.label_button = QPushButton("Обучающая цель")
        self.confirm_button = QPushButton("Смотрю на цель · Enter")
        self.confirm_button.hide()
        buttons = (
            (self.pause_button, self.toggle_pause),
            (QPushButton("Заново · R"), self.restart),
            (self.label_button, self.present_label_target),
            (self.confirm_button, self.confirm_label_target),
            (QPushButton("Выйти · Esc"), self.request_exit),
        )
        for button, action in buttons:
            button.setStyleSheet(
                "QPushButton { background:#243846; color:#f0f6f7; border:1px solid #526778; "
                "padding:7px 10px; border-radius:6px } QPushButton:hover { background:#395466 } "
                "QPushButton:disabled { color:#a0a9ad; border-color:#394956 }"
            )
            button.clicked.connect(action)
            toolbar.addWidget(button)
        toolbar.addStretch()
        layout.addLayout(toolbar)
        for key, action in (("Space", self.toggle_pause), ("R", self.restart),
                            ("Escape", self.request_exit), ("Return", self.confirm_label_target)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)

    @property
    def use_mouse(self):
        return self._use_mouse

    @use_mouse.setter
    def use_mouse(self, value):
        self._use_mouse = bool(value)
        self._clear_input()
        self._update_controls()

    @property
    def accepted_fixations(self):
        return tuple(self._fixations)

    def restart(self):
        self.last_observation = -math.inf
        self.last_gaze_timestamp = -math.inf
        self._mouse_position = None
        self.gaze = None
        self.valid_time = self.near_time = self.offset_sum = self.elapsed = 0.
        self.score = self.misses = self.paddle_returns = 0
        self.hold = self.hazard_hold = 0.
        self.paused = self.complete = False
        self.label_target = None
        self.label_started = None
        self.label_frames = []
        self.label_status = ""
        self._target_route = []
        self.target = self.comet_at(0.) if self.mode == "comet" else self.new_target()
        self.letters = self.new_letters()
        self.guess_index = self.rng.randrange(len(self.letters))
        self.guess_focus = self.guess_locked = None
        self.ball = (.50, .72)
        self.velocity = (.33, -.44)
        self.paddle = .50
        self.blocks = {(col, row) for col in range(7) for row in range(3)}
        self.timer.start()
        self._update_controls()
        self.update()

    def _clear_input(self):
        self.gaze = self._mouse_position = None
        self.last_gaze_timestamp = -math.inf
        self.hold = self.hazard_hold = 0.
        self.guess_focus = None

    def _update_controls(self):
        self.pause_button.setText("Продолжить · Пробел" if self.paused else "Пауза · Пробел")
        self.pause_button.setEnabled(not self.complete)
        self.label_button.setText("Отменить цель" if self.label_target is not None else "Обучающая цель")
        self.label_button.setVisible(not self.use_mouse)
        self.label_button.setEnabled(not self.complete and len(self._fixations) < len(_LABEL_ROUTE))
        self.confirm_button.setVisible(self.label_target is not None and not self.use_mouse)
        self.confirm_button.setEnabled(self.label_started is None and not self.paused)

    def toggle_pause(self):
        if self.complete:
            return
        self.paused = not self.paused
        self._clear_input()
        if self.label_started is not None:
            self.label_started = None
            self.label_frames.clear()
        self._update_controls()
        self.update()

    def request_exit(self):
        if not self._closed:
            self._closed = True
            self.timer.stop()
            self.exit_requested.emit()
            self.close()

    def closeEvent(self, event):
        event.accept()
        if not self._closed:
            self._closed = True
            self.timer.stop()
            self.exit_requested.emit()

    def new_target(self):
        if not self._target_route:
            self._target_route = list(_TARGET_GRID)
            self.rng.shuffle(self._target_route)
            if hasattr(self, "target") and math.dist(self.target, self._target_route[-1]) < .16:
                self._target_route[-1], self._target_route[0] = self._target_route[0], self._target_route[-1]
        x, y = self._target_route.pop()
        return (x + self.rng.uniform(-.027, .027), y + self.rng.uniform(-.027, .027))

    def new_letters(self):
        return self.rng.sample(list("ЕИНСТРОЛАКМВДПГУ"), 4)

    def point(self, x, y):
        return QPointF(x * self.width(), y * self.height())

    def observe(self, local_position, timestamp, *, features=None, quality=1., eyes_closed=False):
        if self.use_mouse or self.paused or self.complete or not math.isfinite(timestamp):
            return
        if timestamp <= self.last_observation:
            return
        self.last_observation = timestamp
        eye_visible = not eyes_closed and math.isfinite(quality) and quality >= .56
        if self.label_target is not None:
            self._observe_label(features if eye_visible else None, timestamp)
            return
        if not eye_visible or local_position is None or not all(math.isfinite(v) for v in local_position):
            self._clear_input()
            return
        self._observe_position(local_position, timestamp)

    def _observe_position(self, local_position, timestamp):
        x, y = (local_position[0] / max(1, self.width()), local_position[1] / max(1, self.height()))
        if not (0 <= x <= 1 and 0 <= y <= 1):
            self._clear_input()
            return
        delta = timestamp - self.last_gaze_timestamp
        previous = self.gaze
        if delta > _TRACKING_GAP:
            self.hold = self.hazard_hold = 0.
            self.guess_focus = None
        self.gaze = (x, y)
        self.last_gaze_timestamp = timestamp
        if previous is not None and 0 < delta <= _TRACKING_GAP:
            self._advance(previous, (x, y), delta)

    def mouseMoveEvent(self, event):
        if self.use_mouse:
            position = event.position()
            self._mouse_position = (position.x(), position.y())

    def leaveEvent(self, event):
        if self.use_mouse:
            self._clear_input()
        super().leaveEvent(event)

    def step(self):
        now = self.clock()
        if self.use_mouse and not self.paused and not self.complete and self._mouse_position is not None:
            self._observe_position(self._mouse_position, now)
        elif now - self.last_gaze_timestamp > _TRACKING_GAP and self.gaze is not None:
            self._clear_input()
        if self.label_started is not None and now - self.label_started > 3.:
            self.label_started = None
            self.label_frames.clear()
            self.label_status = "Устойчивого взгляда не хватило. Попробуй ещё раз."
            self._update_controls()
        self.update()

    def _finish(self):
        self.complete = True
        self._clear_input()
        self._update_controls()
        self.finished.emit({
            "mode": self.mode, "source": "mouse" if self.use_mouse else "camera",
            "score": self.score, "misses": self.misses,
            "paddle_returns": self.paddle_returns if self.mode == "arkanoid" else None,
            "valid_seconds": round(self.valid_time, 2),
            "inside_seconds": round(self.near_time, 2),
            "accepted_fixations": len(self._fixations),
            "mean_error_px": round(self.offset_sum / self.valid_time, 1)
            if self.valid_time and self.mode != "arkanoid" else None,
        })

    def _advance(self, previous, gaze, dt):
        dt = min(dt, _ROUND_SECONDS - self.elapsed)
        if dt <= 0.:
            return
        self.elapsed += dt
        self.valid_time += dt
        if self.mode == "comet":
            self.target = self.comet_at(self.elapsed)
        elif self.mode == "guess":
            self.target = self.guess_position(self.guess_index)
        if self.mode == "arkanoid":
            for _ in range(substeps := max(1, math.ceil(dt / .012))):
                self.step_ball(gaze, dt / substeps)
                if not self.blocks or self.misses >= 5:
                    break
        elif self.mode == "guess":
            self.step_guess(gaze, dt)
        else:
            self.step_target(previous, gaze, dt)
        if self.elapsed + 1e-8 >= _ROUND_SECONDS or (self.mode == "arkanoid" and (not self.blocks or self.misses >= 5)):
            self._finish()

    @staticmethod
    def comet_at(elapsed):
        return (.50 + .34 * math.sin(elapsed * .79), .55 + .23 * math.sin(elapsed * 1.17))

    @property
    def shark_position(self):
        return (.50 + .36 * math.sin(self.elapsed * 1.32), .69)

    def distance_px(self, first, second):
        return math.hypot((first[0] - second[0]) * self.width(), (first[1] - second[1]) * self.height())

    def step_target(self, previous, gaze, dt):
        distance = self.distance_px(gaze, self.target)
        self.offset_sum += distance * dt
        radius = min(self.width(), self.height()) * .061
        if (self.mode == "water" and self.distance_px(gaze, self.shark_position) < radius
                and self.distance_px(previous, self.shark_position) < radius):
            self.hazard_hold += dt
            if self.hazard_hold - dt < .24 <= self.hazard_hold:
                self.misses += 1
                self.score = max(0, self.score - 1)
            self.hold = 0.0
            return
        self.hazard_hold = 0.0
        if distance >= radius or self.distance_px(previous, self.target) >= radius:
            self.hold = 0.0
            return
        self.near_time += dt
        self.hold += dt
        if self.hold + 1e-8 < _HOLD_SECONDS:
            return
        self.score += 1
        self.hold = 0.0
        if self.mode != "comet":
            self.target = self.new_target()

    @staticmethod
    def guess_position(index):
        return (.23 + .18 * index, .55)

    def guess_rect(self, index):
        anchor = self.point(*self.guess_position(index))
        half = min(self.width() * .072, self.height() * .115)
        return QRectF(anchor.x() - half, anchor.y() - half, 2 * half, 2 * half)

    def step_guess(self, gaze, dt):
        self.offset_sum += self.distance_px(gaze, self.target) * dt
        position = self.point(*gaze)
        selected = next((i for i in range(len(self.letters)) if self.guess_rect(i).contains(position)), None)
        if selected == self.guess_index:
            self.near_time += dt
        if self.guess_locked is not None:
            if selected != self.guess_locked:
                self.guess_locked = None
            self.hold = 0.
            return
        if selected != self.guess_focus:
            self.guess_focus = selected
            self.hold = 0.
            return
        if selected is None:
            return
        self.hold += dt
        if self.hold + 1e-8 < _HOLD_SECONDS:
            return
        self.guess_locked = selected
        self.hold = 0.
        if selected == self.guess_index:
            self.score += 1
            self.letters = self.new_letters()
            self.guess_index = self.rng.randrange(len(self.letters))
        else:
            self.misses += 1

    def present_label_target(self):
        if self.use_mouse or self.complete or len(self._fixations) >= len(_LABEL_ROUTE):
            return
        self._clear_input()
        if self.label_target is not None:
            self.label_target = self.label_started = None
        else:
            self.label_target = _LABEL_ROUTE[len(self._fixations)]
            self.label_started = None
        self.label_frames.clear()
        self.label_status = ""
        self._update_controls()
        self.update()

    def confirm_label_target(self):
        if self.label_target is None or self.use_mouse or self.paused or self.label_started is not None:
            return
        self.label_started = self.clock()
        self.label_status = ""
        self.label_frames.clear()
        self._update_controls()

    def _observe_label(self, features, timestamp):
        if self.label_started is None or timestamp - self.label_started < .22:
            return
        if features is None:
            self.label_frames.clear()
            return
        row = np.asarray(features, dtype=float)
        if row.shape != (10,) or not np.isfinite(row).all():
            return
        if self.label_frames and timestamp - self.label_frames[-1][0] > _TRACKING_GAP:
            self.label_frames.clear()
        self.label_frames.append((timestamp, row))
        self.label_frames = [(t, item) for t, item in self.label_frames if timestamp - t <= 1.2]
        if timestamp - self.label_frames[0][0] < .60 or len(self.label_frames) < 7:
            return
        clean = stable_fixation_frames([item for _, item in self.label_frames], min_frames=7)
        if clean is None:
            return
        identifier = f"practice-{len(self._fixations) + 1}"
        self._fixations.append(Point(self.label_target, clean, identifier, self._session, "practice"))
        self.label_target = self.label_started = None
        self.label_frames.clear()
        self._update_controls()

    def step_ball(self, gaze, dt):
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
        for col, row in sorted(self.blocks):
            left, top = .118 + .11 * col, .218 + .066 * row
            right, bottom = left + .124, top + .069
            if left <= next_x <= right and top <= next_y <= bottom:
                self.blocks.remove((col, row))
                self.score += 1
                if y < top or y > bottom:
                    vy = -vy
                    next_y = y
                else:
                    vx = -vx
                    next_x = x
                break
        if vy > 0 and y <= .855 <= next_y and abs(next_x - self.paddle) < .12:
            next_y, vy = .855, -abs(vy)
            vx = min(.58, max(-.58, vx + (next_x - self.paddle) * 1.5))
            self.paddle_returns += 1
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
        remaining = max(0, math.ceil(_ROUND_SECONDS - self.elapsed))
        p.drawText(28, 102,
                   f"{controls}   ·   Очки {self.score}   ·   Промахи {self.misses}   ·   Осталось {remaining} с")
        if self.label_target is not None and not self.paused:
            self.paint_label_target(p)
            return
        if self.mode == "arkanoid":
            self.paint_arkanoid(p)
        elif self.mode == "guess":
            self.paint_guess(p)
        else:
            self.paint_target(p)
        if self.gaze and self.clock() - self.last_gaze_timestamp < _TRACKING_GAP:
            p.setPen(QPen(QColor("#f5fbfb"), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(self.point(*self.gaze), 5, 5)
        if self.complete:
            self.paint_status(p, f"Игра окончена. Очки {self.score}.")
        elif self.paused:
            self.paint_status(p, "Пауза")
        elif self.gaze is None:
            self.paint_status(p, "Перемести мышь в поле игры" if self.use_mouse else "Камера ждёт взгляд")

    def paint_status(self, p, message):
        width = min(self.width() * .49, 320)
        bounds = QRectF(self.width() - width - 24, 16, width, 34)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#243846"))
        p.drawRoundedRect(bounds, 6, 6)
        p.setPen(QColor("#edf4f5"))
        p.setFont(QFont("Segoe UI", 12))
        p.drawText(bounds, Qt.AlignmentFlag.AlignCenter, message)

    def paint_label_target(self, p):
        bounds = QRectF(self.width() * .15, max(110, self.height() * .16), self.width() * .70, 32)
        message = self.label_status or (
            "Собираю образец. Удерживай взгляд на кружке." if self.label_started is not None
            else "Посмотри на кружок и нажми Enter, чтобы подтвердить цель."
        )
        p.drawText(bounds, Qt.AlignmentFlag.AlignCenter, message)
        center = self.point(*self.label_target)
        p.setPen(QPen(QColor("#f7ca91"), 3))
        p.setBrush(QColor("#263f53"))
        p.drawEllipse(center, 22, 22)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#eaf3f3"))
        p.drawEllipse(center, 4, 4)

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
                   f"Найди букву  {self.letters[self.guess_index]}")
        for i, letter in enumerate(self.letters):
            rect = self.guess_rect(i)
            if self.guess_locked == i:
                p.setPen(QPen(QColor("#e7b08d"), 2))
            elif self.guess_focus == i:
                p.setPen(QPen(QColor("#79d5bb"), 2))
            else:
                p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#263f53"))
            p.drawRoundedRect(rect, 14, 14)
            p.setPen(QColor("#f2f7f5"))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, letter)

    def paint_target(self, p):
        center = self.point(*self.target)
        if self.mode == "water":
            shark = self.point(*self.shark_position)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#63849d"))
            p.drawEllipse(shark, 42, 13)
            p.drawPolygon(shark + QPointF(-17, 0), shark + QPointF(0, -31), shark + QPointF(21, 0))
        elif self.mode == "comet":
            p.setPen(Qt.PenStyle.NoPen)
            for i in range(5, 0, -1):
                tail = self.point(*self.comet_at(max(0., self.elapsed - .055 * i)))
                p.setBrush(QColor(160, 212, 203, 100 - 13 * i))
                p.drawEllipse(tail, 8 - i, 8 - i)
        p.setPen(QPen(QColor("#79d5bb"), 2))
        p.setBrush(QColor("#233f4d"))
        p.drawEllipse(center, 28, 28)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#b9f4d5"))
        p.drawEllipse(center, 10, 10)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#f7ca91"), 4))
        p.drawArc(QRectF(center.x()-34, center.y()-34, 68, 68), 90*16, int(-360*16*self.hold/_HOLD_SECONDS))


_CHECK_STRATA = tuple((left, top, right, bottom)
                      for top, bottom in ((.15, .31), (.40, .59), (.69, .85))
                      for left, right in ((.15, .40), (.60, .85)))
_PURSUIT_LEG_SECONDS = 1.8
_PURSUIT_BIN_SECONDS = .22
_PURSUIT_WARMUP = .50


class AccuracyRun:
    """Independent normal and shifted pose blocks, with measured coverage."""
    def __init__(self, profile, size, now, *, moving=False, seed=None):
        self.profile = profile
        self.size = size
        self.moving = bool(moving)
        self.seed = random.SystemRandom().randrange(2**32) if seed is None else seed
        self.index = 0
        self.pose = "normal"
        self.waiting = False
        self.points = []
        self.frames = []
        self.pursuit_samples = {}
        self.started = now
        self.session = str(uuid.uuid4())
        self.missing = {"normal": 0, "head_shift": 0}
        self.done = False
        self.last_timestamp = -math.inf
        bounds = getattr(profile, "keyboard_bounds", None)
        key_size = getattr(profile, "keyboard_key_size", None)
        self.hit_box = tuple(dimension / 2 for dimension in key_size) if key_size else (.045, .055)
        self.targets = self._fresh_targets(bounds)
        self.pursuit_duration = _PURSUIT_WARMUP + _PURSUIT_LEG_SECONDS * (len(self.targets) - 1)
        self.expected_per_pose = (
            math.floor((self.pursuit_duration - _PURSUIT_WARMUP) / _PURSUIT_BIN_SECONDS)
            if self.moving else len(self.targets)
        )
        self._moving_target = self.targets[0]

    def _fresh_targets(self, bounds):
        rng = random.Random(self.seed)
        excluded = [point.xy for point in (*self.profile.training, *getattr(self.profile, "verification", ()))]
        left, top, width, height = bounds or (0., 0., 1., 1.)
        targets = []
        for x_min, y_min, x_max, y_max in _CHECK_STRATA:
            candidates = [(left + width * rng.uniform(x_min, x_max), top + height * rng.uniform(y_min, y_max))
                          for _ in range(32)]
            reference = excluded + targets
            target = max(candidates, key=lambda xy: min((math.dist(xy, point) for point in reference), default=1.))
            targets.append(target)
        rng.shuffle(targets)
        return tuple(targets)

    @property
    def target(self):
        if self.done or self.waiting:
            return None
        return self._moving_target if self.moving else self.targets[self.index]

    def target_at(self, timestamp):
        """Pursuit stimulus at a capture timestamp, without estimating sensor or display latency."""
        segment_pos = min(len(self.targets) - 1, max(0., timestamp - self.started - _PURSUIT_WARMUP)
                          / _PURSUIT_LEG_SECONDS)
        leg = min(len(self.targets) - 2, int(segment_pos))
        frac = segment_pos - leg
        ease = frac * frac * (3 - 2 * frac)
        start, end = self.targets[leg:leg + 2]
        return tuple(a + (b - a) * ease for a, b in zip(start, end))

    def advance_pose(self, now):
        if not self.waiting:
            return
        self.pose = "head_shift"
        self.waiting = False
        self.index = 0
        self.started = now
        self._moving_target = self.targets[0]

    def consume(self, observation):
        timestamp = observation.timestamp
        if self.target is None or not math.isfinite(timestamp) or timestamp <= self.last_timestamp:
            return
        self.last_timestamp = timestamp
        if (observation.features is None or not math.isfinite(observation.quality) or observation.quality < .58
                or getattr(observation, "closed", False) or any(getattr(observation, "eye_closed", (False, False)))):
            return
        features = np.asarray(observation.features, dtype=float)
        if features.shape != (10,) or not np.isfinite(features).all():
            return
        elapsed = timestamp - self.started
        if self.moving:
            position = (elapsed - _PURSUIT_WARMUP) / _PURSUIT_BIN_SECONDS
            if 0 <= position < self.expected_per_pose:
                index = int(position)
                distance = abs(position - index - .5)
                previous = self.pursuit_samples.get(index)
                if previous is None or distance < previous[0]:
                    self.pursuit_samples[index] = (distance, self.target_at(timestamp), features)
        elif elapsed >= .68:
            self.frames.append((timestamp, features))

    def progress(self, now):
        if self.moving:
            return min(1., max(0., (now - self.started) / self.pursuit_duration))
        return min(1.0, max(0.0, (now - self.started - .68) / .95))

    def tick(self, now):
        elapsed = now - self.started
        if self.target is None:
            return
        if self.moving:
            self._moving_target = self.target_at(now)
            if elapsed >= self.pursuit_duration:
                self.points.extend(
                    Point(xy, features, f"{self.session}-{self.pose}-{index}", self.session, self.pose)
                    for index, (_, xy, features) in sorted(self.pursuit_samples.items())
                )
                self.missing[self.pose] = self.expected_per_pose - len(self.pursuit_samples)
                self.pursuit_samples.clear()
                self._end_pose()
            return
        if elapsed < 1.63:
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
            self._end_pose()

    def _end_pose(self):
        if self.pose == "normal":
            self.waiting = True
        else:
            self.done = True

    def _coverage(self, pose):
        return sum(point.pose == pose for point in self.points)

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
        comparison = algorithms(self.profile.training, self.points, self.size, hit_box=self.hit_box) if self.points else {}
        if self.moving:
            for record in [*measured.values(), *(row["all"] for row in comparison.values()),
                           *(block for row in comparison.values() for block in row["pose"].values())]:
                record["jitter_px"] = None
        return {
            "source": "camera",
            "session": self.session,
            "seed": self.seed,
            "moving": self.moving,
            "tracking_task": "moving_pursuit" if self.moving else "fixed_fixations",
            "algorithm": getattr(self.profile.model, "algorithm", None),
            "stimulus_leg_seconds": _PURSUIT_LEG_SECONDS if self.moving else None,
            "sampling_bin_seconds": _PURSUIT_BIN_SECONDS if self.moving else None,
            "coverage": {pose: self._coverage(pose) for pose in self.missing},
            "expected_per_pose": self.expected_per_pose,
            "completed": self.done,
            "active_model": measured,
            "observed_pose_change": pose_change,
            "algorithms": comparison,
        }
