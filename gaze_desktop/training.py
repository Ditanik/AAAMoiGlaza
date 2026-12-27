import math
import random
import time
import uuid

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QShortcut
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QPushButton, QSpinBox, QVBoxLayout, QWidget

from .benchmark import algorithms
from .calibration import stable_fixation_frames
from .models import Point, evaluate


GAMES = {
    "firefly": ("Светлячок", "Удерживай взгляд на светлячке, пока он не вспыхнет."),
    "comet": ("Комета", "Сопровождай комету взглядом. Кольцо показывает её текущую цель."),
    "water": ("Вода / Акула", "Веди пловца взглядом. Собирай пузырьки и обходи акулу."),
    "arkanoid": ("Арканоид", "Перемещай платформу взглядом по горизонтали, отбивай шарик и разбивай блоки."),
    "guess": ("Угадайка", "Удерживай взгляд на нужной букве. Отведи взгляд или нажми Backspace для отмены фиксации."),
}

_TARGET_GRID = tuple((x, y) for y in (.27, .49, .76) for x in (.16, .50, .84))
_LABEL_ROUTE = ((.24, .28), (.76, .72), (.76, .28), (.24, .72), (.50, .32), (.50, .70))
_TRACKING_GAP = .24
_ROUND_SECONDS = 35.
_HOLD_SECONDS = .42
_DIFFICULTIES = (
    (.082, .32, .72),
    (.061, _HOLD_SECONDS, 1.),
    (.041, .60, 1.30),
)
_COMET_DELAYS = tuple(i * .025 for i in range(-8, 21))
_PADDLE_TOP = .87
_PADDLE_HALF = .103
_BALL_RADIUS_PX = 9.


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
        self.trial = False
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
        self.difficulty_box = QComboBox(self)
        self.difficulty_box.addItems(("Лёгкая", "Средняя", "Сложная"))
        self.difficulty_box.setCurrentIndex(1)
        self.difficulty_box.setAccessibleName("Сложность")
        self.difficulty_box.setToolTip("Смена сложности начинает новый раунд.")
        self.difficulty_box.setStyleSheet("background:#243846; color:#f0f6f7; padding:6px;")
        if self.mode in ("firefly", "comet", "water"):
            self.difficulty_box.currentIndexChanged.connect(self.restart)
            toolbar.addWidget(self.difficulty_box)
        else:
            self.difficulty_box.hide()
        self.dwell_box = QSpinBox(self)
        self.dwell_box.setRange(250, 1500)
        self.dwell_box.setSingleStep(50)
        self.dwell_box.setValue(round(1000 * _HOLD_SECONDS))
        self.dwell_box.setPrefix("Фиксация ")
        self.dwell_box.setSuffix(" мс")
        self.dwell_box.setAccessibleName("Время фиксации")
        self.dwell_box.setStyleSheet("background:#243846; color:#f0f6f7; padding:6px;")
        if self.mode == "guess":
            self.dwell_box.valueChanged.connect(self.restart)
            toolbar.addWidget(self.dwell_box)
        else:
            self.dwell_box.hide()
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
        self._watched = (self.difficulty_box, self.dwell_box, *(button for button, _ in buttons))
        for control in self._watched:
            control.installEventFilter(self)
        toolbar.addStretch()
        layout.addLayout(toolbar)
        for key, action in (("Space", self.toggle_pause), ("R", self.restart),
                            ("Escape", self.request_exit), ("Return", self.confirm_label_target)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(action)
        if self.mode == "guess":
            cancel = QShortcut(QKeySequence("Backspace"), self)
            cancel.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            cancel.setAutoRepeat(False)
            cancel.activated.connect(self.cancel_guess)

    @property
    def use_mouse(self):
        return self._use_mouse

    @use_mouse.setter
    def use_mouse(self, value):
        value = bool(value)
        if value != self._use_mouse and not self._closed:
            self._use_mouse = value
            self.restart()

    @property
    def accepted_fixations(self):
        return tuple(self._fixations)

    def restart(self):
        if self._closed:
            return
        self.last_observation = self.clock()
        self.last_gaze_timestamp = -math.inf
        self._mouse_position = None
        self.gaze = None
        self.valid_time = self.near_time = self.offset_sum = self.elapsed = 0.
        self.score = self.misses = self.paddle_returns = 0
        self.result = None
        self.target_since = 0.
        self.target_acquired = None
        self.acquisition_times = []
        self.selection_times = []
        self.fixation_offsets = []
        self.fixation_spread = []
        self.pursuit_duration = 0.
        self.pursuit_errors = np.zeros(len(_COMET_DELAYS))
        self.pursuit_motion_error = self.pursuit_motion_time = 0.
        self.turn_error = self.turn_time = 0.
        self.hold = self.hazard_hold = 0.
        self.paused = self.complete = False
        self.label_target = None
        self.label_started = None
        self.label_frames = []
        self.label_status = ""
        self._target_route = []
        self.target = self.comet_at(0.) if self.mode == "comet" else self.new_target()
        self.player = None
        self.shark_locked = False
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

    @property
    def dwell_seconds(self):
        return self.dwell_box.value() / 1000 if self.mode == "guess" else self.difficulty[1]

    @property
    def difficulty(self):
        return _DIFFICULTIES[self.difficulty_box.currentIndex()]

    @property
    def target_radius(self):
        return min(self.width(), self.height()) * self.difficulty[0]

    def _clear_input(self):
        self._mouse_position = None
        self._reset_continuity()

    def _reset_continuity(self):
        self.gaze = None
        self.last_gaze_timestamp = -math.inf
        self.hold = self.hazard_hold = 0.
        self.guess_focus = None
        self.target_acquired = None
        self.player = None
        self.fixation_offsets.clear()

    def _update_controls(self):
        self.pause_button.setText("Продолжить · Пробел" if self.paused else "Пауза · Пробел")
        self.pause_button.setEnabled(not self.complete)
        self.label_button.setText("Отменить цель" if self.label_target is not None else "Обучающая цель")
        self.label_button.setVisible(not self.use_mouse)
        self.label_button.setEnabled(not self.complete and len(self._fixations) < len(_LABEL_ROUTE))
        self.confirm_button.setVisible(self.label_target is not None and not self.use_mouse)
        self.confirm_button.setEnabled(self.label_started is None and not self.paused)
        self.difficulty_box.setEnabled(self.label_target is None)

    def toggle_pause(self):
        if self.complete:
            return
        self.paused = not self.paused
        self._clear_input()
        self.last_observation = self.clock()
        if self.label_started is not None:
            self.label_started = None
            self.label_frames.clear()
        self._update_controls()
        self.update()

    def request_exit(self):
        if not self._closed:
            self.close()

    def closeEvent(self, event):
        event.accept()
        if not self._closed:
            self._closed = True
            for control in self._watched:
                control.removeEventFilter(self)
            self.timer.stop()
            self._clear_input()
            self.label_frames.clear()
            self.exit_requested.emit()

    def new_target(self):
        if not self._target_route:
            self._target_route = (
                [(x, y) for y in (.27, .48, .82) for x in (.16, .50, .84)]
                if self.mode == "water" else list(_TARGET_GRID)
            )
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
        if self._closed or self.use_mouse or self.paused or self.complete or not math.isfinite(timestamp):
            return
        age = self.clock() - timestamp
        if timestamp <= self.last_observation or not 0 <= age <= _TRACKING_GAP:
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
            self._reset_continuity()
            previous = None
        self.gaze = (x, y)
        self.last_gaze_timestamp = timestamp
        if previous is not None and 0 < delta <= _TRACKING_GAP:
            self._advance(previous, (x, y), delta)

    def mouseMoveEvent(self, event):
        if self.use_mouse:
            position = event.position()
            self._mouse_position = (position.x(), position.y())

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Enter and self.use_mouse:
            self._clear_input()
        return super().eventFilter(watched, event)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            if not self.paused and not self.complete:
                self.toggle_pause()
        super().changeEvent(event)

    def resizeEvent(self, event):
        self._clear_input()
        self.label_started = None
        self.label_frames.clear()
        self.last_observation = self.clock()
        self._update_controls()
        super().resizeEvent(event)

    def leaveEvent(self, event):
        if self.use_mouse:
            self._clear_input()
        super().leaveEvent(event)

    def step(self):
        if self._closed or self.complete:
            return
        now = self.clock()
        if self.use_mouse and not self.paused and not self.complete and self._mouse_position is not None:
            self._observe_position(self._mouse_position, now)
        elif now - self.last_gaze_timestamp > _TRACKING_GAP and self.gaze is not None:
            self._clear_input()
        self._expire_label(now)
        self.update()

    def _expire_label(self, now):
        if self.label_started is not None and now - self.label_started > 3.:
            self.label_started = None
            self.label_frames.clear()
            self.label_status = "Устойчивого взгляда не хватило. Попробуй ещё раз."
            self._update_controls()

    def _finish(self):
        self.complete = True
        self.timer.stop()
        self._clear_input()
        self._update_controls()
        self.result = {
            "mode": self.mode, "source": "mouse" if self.use_mouse else "camera",
            "score": self.score, "misses": self.misses,
            "paddle_returns": self.paddle_returns if self.mode == "arkanoid" else None,
            "valid_seconds": round(self.valid_time, 2),
            "inside_seconds": round(self.near_time, 2),
            "accepted_fixations": len(self._fixations) if not self.use_mouse else 0,
            "mean_error_px": round(self.offset_sum / self.valid_time, 1)
            if self.valid_time and self.mode != "arkanoid" else None,
        }
        if self.mode == "firefly":
            shown = self.score + (self.elapsed - self.target_since >= self.dwell_seconds)
            self.result.update(
                targets_with_time_to_select=shown,
                success_rate=round(self.score / shown, 3) if shown else None,
                median_acquisition_ms=self._median_ms(self.acquisition_times),
                median_fixation_spread_px=round(float(np.median(self.fixation_spread)), 1)
                if self.fixation_spread else None,
            )
        elif self.mode == "comet":
            self.result.update(self._pursuit_result())
        elif self.mode == "guess":
            attempts = self.score + self.misses
            self.result.update(
                accuracy=round(self.score / attempts, 3) if attempts else None,
                correct_choices_per_minute=round(60 * self.score / self.valid_time, 1) if self.valid_time else None,
                median_selection_ms=self._median_ms(self.selection_times),
                dwell_ms=self.dwell_box.value(),
            )
        if self.mode in ("firefly", "comet", "water"):
            self.result["difficulty"] = self.difficulty_box.currentIndex() + 1
        self.update()
        self.finished.emit(self.result.copy())

    @staticmethod
    def _median_ms(seconds):
        return round(float(np.median(seconds)) * 1000) if seconds else None

    def _advance(self, previous, gaze, dt):
        dt = min(dt, _ROUND_SECONDS - self.elapsed)
        if dt <= 0.:
            return
        if self.mode == "arkanoid":
            substeps = max(1, math.ceil(dt / .012))
            dt /= substeps
            for _ in range(substeps):
                self.elapsed += dt
                self.valid_time += dt
                self.step_ball(gaze, dt)
                if not self.blocks or self.misses >= 5:
                    break
        else:
            self.elapsed += dt
            self.valid_time += dt
        if self.mode == "comet":
            previous_target = self.target
            self.target = self.comet_at(self.elapsed)
            self._measure_pursuit(previous_target, previous, gaze, dt)
        elif self.mode == "guess":
            self.target = self.guess_position(self.guess_index)
        if self.mode == "guess":
            self.step_guess(gaze, dt)
        elif self.mode != "arkanoid":
            self.step_target(previous, gaze, dt)
        if self.elapsed + 1e-8 >= _ROUND_SECONDS or (self.mode == "arkanoid" and (not self.blocks or self.misses >= 5)):
            self._finish()

    def comet_at(self, elapsed):
        phase = elapsed * self.difficulty[2]
        level = self.difficulty_box.currentIndex()
        if level == 0:
            return (.50 + .34 * math.sin(phase * .79), .53 + .23 * math.cos(phase * .79))
        if level == 2:
            return (.50 + .34 * math.sin(phase * .79), .55 + .23 * math.sin(phase * 1.58))
        return (.50 + .34 * math.sin(phase * .79), .55 + .23 * math.sin(phase * 1.17))

    def _measure_pursuit(self, previous_target, previous_gaze, gaze, dt):
        if self.elapsed >= max(_COMET_DELAYS):
            # Compare the same samples against each shifted trajectory. Absolute bias remains
            # part of the mean spatial error, while lag uses the shape of the error curve.
            for index, lag in enumerate(_COMET_DELAYS):
                self.pursuit_errors[index] += self.distance_px(gaze, self.comet_at(self.elapsed - lag)) ** 2 * dt
            self.pursuit_duration += dt
        if dt <= .09:
            gaze_delta = (gaze[0] - previous_gaze[0], gaze[1] - previous_gaze[1])
            target_delta = (self.target[0] - previous_target[0], self.target[1] - previous_target[1])
            self.pursuit_motion_error += self.distance_px(gaze_delta, target_delta)
            self.pursuit_motion_time += dt
        before = self.comet_at(self.elapsed - .16)
        after = self.comet_at(self.elapsed + .16)
        if any((mid - lo) * (hi - mid) <= 0 for lo, mid, hi in zip(before, self.target, after)):
            self.turn_error += self.distance_px(gaze, self.target) * dt
            self.turn_time += dt

    def _pursuit_result(self):
        lag = None
        if self.pursuit_duration >= 6. and self.near_time >= .30 * self.valid_time:
            best = int(np.argmin(self.pursuit_errors))
            rmse = np.sqrt(self.pursuit_errors / self.pursuit_duration)
            if 0 < best < len(_COMET_DELAYS) - 1 and np.ptp(rmse) > 2.:
                lag = round(1000 * _COMET_DELAYS[best])
        return {
            "estimated_lag_ms": lag,
            "motion_deviation_px_per_s": round(self.pursuit_motion_error / self.pursuit_motion_time, 1)
            if self.pursuit_motion_time else None,
            "mean_turn_error_px": round(self.turn_error / self.turn_time, 1) if self.turn_time else None,
            "turn_seconds": round(self.turn_time, 2),
        }

    @property
    def shark_position(self):
        return (.50 + .36 * math.sin(self.elapsed * self.difficulty[2] * 1.32), .65)

    def distance_px(self, first, second):
        return math.hypot((first[0] - second[0]) * self.width(), (first[1] - second[1]) * self.height())

    def step_target(self, previous, gaze, dt):
        distance = self.distance_px(gaze, self.target)
        self.offset_sum += distance * dt
        inside = distance < self.target_radius
        if self.mode == "water":
            self.player = gaze
            if self.inside_shark(gaze):
                if self.inside_shark(previous) and not self.shark_locked:
                    self.hazard_hold += dt
                    if self.hazard_hold + 1e-8 >= .24:
                        self.misses += 1
                        self.score = max(0, self.score - 1)
                        self.shark_locked = True
                self.hold = 0.
                return
            self.shark_locked = False
            self.hazard_hold = 0.
        if not inside or self.distance_px(previous, self.target) >= self.target_radius:
            if self.mode == "firefly" and not inside:
                self.target_acquired = None
            self.hold = 0.0
            self.fixation_offsets.clear()
            return
        self.near_time += dt
        self.hold += dt
        if self.mode == "firefly":
            if self.target_acquired is None:
                self.target_acquired = self.elapsed - dt
            self.fixation_offsets.append((gaze[0] * self.width(), gaze[1] * self.height(), dt))
        if self.hold + 1e-8 < self.dwell_seconds:
            return
        self.score += 1
        self.hold = 0.0
        if self.mode == "firefly":
            self.acquisition_times.append(self.target_acquired - self.target_since)
            locations = np.asarray(self.fixation_offsets)
            mean_xy = np.average(locations[:, :2], weights=locations[:, 2], axis=0)
            distances_sq = np.square(locations[:, :2] - mean_xy).sum(axis=1)
            self.fixation_spread.append(math.sqrt(np.average(distances_sq, weights=locations[:, 2])))
            self.target_acquired = None
            self.fixation_offsets.clear()
        if self.mode != "comet":
            self.target = self.new_target()
            self.target_since = self.elapsed

    def inside_shark(self, position):
        x, y = self.shark_position
        width, height = self.shark_radii
        return math.hypot((position[0] - x) * self.width() / (width + 10),
                          (position[1] - y) * self.height() / (height + 10)) <= 1.

    @property
    def shark_radii(self):
        return max(1., self.width() * .047), max(1., self.height() * .027)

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
        if self.hold + 1e-8 < self.dwell_seconds:
            return
        self.guess_locked = selected
        self.hold = 0.
        if selected == self.guess_index:
            self.score += 1
            self.selection_times.append(self.elapsed - self.target_since)
            self.target_since = self.elapsed
            self.letters = self.new_letters()
            self.guess_index = self.rng.choice([i for i in range(len(self.letters)) if i != selected])
        else:
            self.misses += 1

    def cancel_guess(self):
        if self.mode == "guess" and self.guess_focus is not None and not self.complete:
            self.guess_locked = self.guess_focus
            self.guess_focus = None
            self.hold = 0.
            self.update()

    def present_label_target(self):
        if self._closed or self.use_mouse or self.complete or len(self._fixations) >= len(_LABEL_ROUTE):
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
        if self._closed or self.label_target is None or self.use_mouse or self.paused or self.label_started is not None:
            return
        self.label_started = self.clock()
        self.label_status = ""
        self.label_frames.clear()
        self._update_controls()

    def _observe_label(self, features, timestamp):
        self._expire_label(timestamp)
        if self.label_started is None or timestamp - self.label_started < .22:
            return
        if features is None:
            self.label_frames.clear()
            return
        row = np.asarray(features, dtype=float)
        if row.shape != (10,) or not np.isfinite(row).all():
            self.label_frames.clear()
            return
        if self.label_frames and timestamp - self.label_frames[-1][0] > _TRACKING_GAP:
            self.label_frames.clear()
        self.label_frames.append((timestamp, row.copy()))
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
        desired = min(1. - _PADDLE_HALF, max(_PADDLE_HALF, gaze[0]))
        self.paddle += (desired - self.paddle) * min(1.0, dt * 13)
        x, y = self.ball
        vx, vy = self.velocity
        rx = _BALL_RADIUS_PX / max(1, self.width())
        ry = _BALL_RADIUS_PX / max(1, self.height())
        next_x, next_y = x + vx * dt, y + vy * dt
        if next_x < rx:
            next_x, vx = rx, abs(vx)
        elif next_x > 1. - rx:
            next_x, vx = 1. - rx, -abs(vx)
        if next_y < .16 + ry:
            vy = abs(vy)
            next_y = .16 + ry
        for col, row in sorted(self.blocks):
            left, top, right, bottom = self.block_bounds(col, row)
            dx = next_x - min(right, max(left, next_x))
            dy = next_y - min(bottom, max(top, next_y))
            if math.hypot(dx / rx, dy / ry) > 1. or (vx * dx + vy * dy > 0):
                continue
            self.blocks.remove((col, row))
            self.score += 1
            if abs(dy / ry) >= abs(dx / rx):
                next_y, vy = y, -vy
            else:
                next_x, vx = x, -vx
            break
        paddle_contact = _PADDLE_TOP - ry
        if vy > 0 and y <= paddle_contact <= next_y and next_y > y:
            contact_x = x + (next_x - x) * ((paddle_contact - y) / (next_y - y))
            offset = contact_x - self.paddle
            if abs(offset) <= _PADDLE_HALF + rx:
                next_y, vy = paddle_contact, -abs(vy)
                vx = min(.58, max(-.58, vx + offset * 1.5))
                self.paddle_returns += 1
        if next_y > .94 + ry:
            self.misses += 1
            next_x, next_y, vy = (.50, .72, -.44)
        self.ball, self.velocity = (next_x, next_y), (vx, vy)

    @staticmethod
    def block_bounds(col, row):
        left, top = .13 + .11 * col, .23 + .066 * row
        return left, top, left + .10, top + .045

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#101c29") if self.mode != "water" else QColor("#0a2941"))
        p.setPen(QColor("#eaf3f3"))
        p.setFont(QFont("Segoe UI", 19, QFont.Weight.DemiBold))
        p.drawText(28, 44, GAMES[self.mode][0])
        p.setFont(QFont("Segoe UI", 12))
        p.drawText(28, 74, GAMES[self.mode][1])
        controls = "Мышь" if self.use_mouse else "Взгляд · пробная модель" if self.trial else "Взгляд"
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
        if self.mode != "water" and self.gaze and self.clock() - self.last_gaze_timestamp < _TRACKING_GAP:
            p.setPen(QPen(QColor("#f5fbfb"), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(self.point(*self.gaze), 5, 5)
        if self.complete:
            self.paint_status(p, f"Игра окончена. Очки {self.score}.")
            self.paint_result(p)
        elif self.paused:
            self.paint_status(p, "Пауза")
        elif self.gaze is None:
            self.paint_status(p, "Перемести мышь в поле игры" if self.use_mouse else "Ожидаю точку взгляда")

    def paint_result(self, p):
        def display(key, unit="", *, multiplier=1):
            value = self.result.get(key)
            return f"{value * multiplier:g}{unit}" if value is not None else "—"

        if self.mode == "firefly":
            details = [
                f"Наведение {display('median_acquisition_ms', ' мс')}",
                f"Разброс фиксации {display('median_fixation_spread_px', ' пикс.')}",
                f"Успешные цели {display('success_rate', '%', multiplier=100)}",
            ]
        elif self.mode == "comet":
            details = [
                f"Оценка отставания {display('estimated_lag_ms', ' мс')}",
                f"Отклонение движения {display('motion_deviation_px_per_s', ' пикс./с')}",
                f"Ошибка на смене направления {display('mean_turn_error_px', ' пикс.')}",
            ]
        elif self.mode == "guess":
            details = [
                f"Точность {display('accuracy', '%', multiplier=100)}",
                f"Темп {display('correct_choices_per_minute', ' верн./мин')}",
                f"Время выбора {display('median_selection_ms', ' мс')}",
            ]
        elif self.mode == "arkanoid":
            details = [f"Отбито платформой {self.paddle_returns}", f"Потеряно мячей {self.misses}"]
        else:
            details = [f"Столкновений с акулой {self.misses}"]
        if self.mode != "arkanoid":
            details.append(f"Средняя ошибка {display('mean_error_px', ' пикс.')}")
        details.append(f"Активная игра {display('valid_seconds', ' с')}")
        bounds = QRectF(self.width() * .23, self.height() * .33, self.width() * .54, self.height() * .33)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#243846"))
        p.drawRoundedRect(bounds, 10, 10)
        p.setPen(QColor("#edf4f5"))
        p.drawText(bounds, Qt.AlignmentFlag.AlignCenter, "\n".join(details))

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
            left, top, right, bottom = self.block_bounds(col, row)
            p.drawRoundedRect(QRectF(self.point(left, top), self.point(right, bottom)), 5, 5)
        p.setBrush(QColor("#a1dfca"))
        p.drawRoundedRect(QRectF(self.point(self.paddle - _PADDLE_HALF, _PADDLE_TOP),
                                self.point(self.paddle + _PADDLE_HALF, .897)), 7, 7)
        p.setBrush(QColor("#fff6dd"))
        p.drawEllipse(self.point(*self.ball), _BALL_RADIUS_PX, _BALL_RADIUS_PX)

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
            if self.guess_focus == i and self.hold > 0.:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#f7ca91"))
                progress = min(1., self.hold / self.dwell_seconds)
                p.drawRoundedRect(QRectF(rect.x() + 8, rect.bottom() - 13, (rect.width() - 16) * progress, 5), 2, 2)

    def paint_target(self, p):
        center = self.point(*self.target)
        if self.mode == "water":
            shark = self.point(*self.shark_position)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#63849d"))
            p.drawEllipse(shark, *self.shark_radii)
            p.drawPolygon(shark + QPointF(-17, 0), shark + QPointF(0, -31), shark + QPointF(21, 0))
        elif self.mode == "comet":
            p.setPen(Qt.PenStyle.NoPen)
            for i in range(5, 0, -1):
                tail = self.point(*self.comet_at(max(0., self.elapsed - .055 * i)))
                p.setBrush(QColor(160, 212, 203, 100 - 13 * i))
                p.drawEllipse(tail, 8 - i, 8 - i)
        p.setPen(QPen(QColor("#79d5bb"), 2))
        p.setBrush(QColor("#233f4d"))
        radius = self.target_radius
        p.drawEllipse(center, radius, radius)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#b9f4d5"))
        p.drawEllipse(center, 10, 10)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#f7ca91"), 4))
        p.drawArc(QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius),
                  90 * 16, int(-360 * 16 * self.hold / self.dwell_seconds))
        if self.mode == "water" and self.player is not None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#f7ca91") if self.shark_locked else QColor("#f5fbfb"))
            p.drawEllipse(self.point(*self.player), 10, 10)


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
        self.pursuit_times = {}
        self.started = now
        self.session = str(uuid.uuid4())
        self.missing = {"normal": 0, "head_shift": 0}
        self.frame_counts = {pose: {"delivered": 0, "valid": 0} for pose in self.missing}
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

    def refocus(self, now):
        if not self.done and not self.waiting:
            self.started = now
            self.frames.clear()
            self.pursuit_samples.clear()
            self._moving_target = self.targets[0]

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
        self.frame_counts[self.pose]["delivered"] += 1
        if (observation.features is None or not math.isfinite(observation.quality) or observation.quality < .58
                or getattr(observation, "closed", False) or any(getattr(observation, "eye_closed", (False, False)))):
            return
        features = np.asarray(observation.features, dtype=float)
        if features.shape != (10,) or not np.isfinite(features).all():
            return
        self.frame_counts[self.pose]["valid"] += 1
        elapsed = timestamp - self.started
        if self.moving:
            position = (elapsed - _PURSUIT_WARMUP) / _PURSUIT_BIN_SECONDS
            if 0 <= position < self.expected_per_pose:
                index = int(position)
                distance = abs(position - index - .5)
                previous = self.pursuit_samples.get(index)
                if previous is None or distance < previous[0]:
                    self.pursuit_samples[index] = (distance, self.target_at(timestamp), features, elapsed)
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
                for index, (_, xy, features, offset) in sorted(self.pursuit_samples.items()):
                    name = f"{self.session}-{self.pose}-{index}"
                    self.points.append(Point(xy, features, name, self.session, self.pose))
                    self.pursuit_times[name] = offset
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

    def _pursuit_lag(self, points):
        # Never realign samples for spatial scoring. Estimate phase lag
        # separately over a common interval with enough movement and coverage.
        if not self.moving or len(points) < .75 * self.expected_per_pose:
            return None
        observed = self.profile.model.predict_many([p.median for p in points]) * self.size
        offsets = [self.pursuit_times[p.identifier] for p in points]
        delays = np.arange(-.20, .61, .025)
        costs = []
        observed -= observed.mean(axis=0)
        energy = np.mean(np.sum(observed**2, axis=1))
        if energy < (.05 * min(self.size))**2:
            return None
        for delay in delays:
            reference = np.array([self.target_at(self.started + t - delay) for t in offsets]) * self.size
            reference -= reference.mean(axis=0)
            costs.append(float(np.mean(np.sum((reference - observed)**2, axis=1))))
        best = int(np.argmin(costs))
        if best in (0, len(delays)-1) or costs[best] > .35 * energy:
            return None
        return round(float(delays[best]) * 1000)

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
        comparison = algorithms(self.profile.training, self.points, self.size, hit_box=self.hit_box,
                                expected_per_pose={pose: self.expected_per_pose for pose in self.missing}) if self.points else {}
        lag = None
        if self.moving:
            for pose, stats in measured.items():
                stats["lag_ms"] = self._pursuit_lag(blocks[pose])
            estimates = [block["lag_ms"] for block in measured.values() if block["lag_ms"] is not None]
            if len(estimates) == 2 and max(estimates) - min(estimates) <= 100:
                lag = round(sum(estimates) / 2)
            for record in [*measured.values(), *(row["all"] for row in comparison.values() if "all" in row),
                           *(block for row in comparison.values() for block in row.get("pose", {}).values())]:
                for field in ("jitter_px", "jitter_normalized", "jitter_box_radii"):
                    record[field] = None
        return {
            "source": "camera",
            "session": self.session,
            "seed": self.seed,
            "moving": self.moving,
            "tracking_task": "moving_pursuit" if self.moving else "fixed_fixations",
            "algorithm": getattr(self.profile.model, "algorithm", None),
            "stimulus_leg_seconds": _PURSUIT_LEG_SECONDS if self.moving else None,
            "sampling_bin_seconds": _PURSUIT_BIN_SECONDS if self.moving else None,
            "pursuit_lag_ms": lag,
            "screen_size": self.size,
            "frame_counts": self.frame_counts,
            "calibration_seconds": (getattr(self.profile, "validation", None) or {}).get("seconds"),
            "coverage": {pose: self._coverage(pose) for pose in self.missing},
            "expected_per_pose": self.expected_per_pose,
            "completed": self.done,
            "active_model": measured,
            "observed_pose_change": pose_change,
            "algorithms": comparison,
        }
