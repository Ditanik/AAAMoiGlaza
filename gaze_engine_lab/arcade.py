"""Local gaze games; the saved profile, when supplied, is read-only."""

from collections import deque
from math import copysign, expm1, hypot, isfinite, pi, sin, sqrt
from time import monotonic

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF, QRadialGradient
from PyQt6.QtWidgets import QWidget

from .calibration import predict


WIDTH, HEIGHT = 960, 640
LEFT, RIGHT, TOP, FLOOR = 34, WIDTH - 34, 96, 586
PADDLE_Y, PADDLE_HALF = 550, 76
BALL_RADIUS, FOLLOW_RADIUS, NEAR_RADIUS = 9, 17, 36
STEP, MAX_DELTA, FRESH_FOR = 1 / 240, .08, .30
TRAINING_DELAY, TRAINING_MAX_GAP, TRAINING_LIMIT = .15, .12, 1800
COLORS = ("#ff8b89", "#ffba76", "#eee088", "#63e6c6", "#78baff")
BRICKS_TOTAL = len(COLORS) * 9
DOTS = QPolygonF(
    QPointF(x, y) for x in range(58, RIGHT - 12, 32) for y in range(116, FLOOR - 12, 32)
)


def clamp(value, lo, hi):
    return max(lo, min(value, hi))


class Breakout:
    """Fixed-step game state, in the same logical coordinates as the painter."""

    def __init__(self):
        self.bricks = [
            (QRectF(54 + col * 97, 122 + row * 36, 76, 25), color)
            for row, color in enumerate(COLORS) for col in range(9)
        ]
        self.paddle = WIDTH / 2
        self.score = 0
        self.lives = 3
        self.state = "serve"
        self.x, self.y = self.paddle, PADDLE_Y - BALL_RADIUS - 1
        self.vx = self.vy = 0.

    def serve(self):
        if self.state == "serve":
            self.vx, self.vy = (135 if self.lives % 2 else -135), -290
            self.state = "play"

    def training_aim(self):
        # A centered paddle damps horizontal speed on each bounce.
        return self.x + (38 if self.x>WIDTH/2 else -38)

    def step(self, dt, aim, mouse):
        if self.state not in ("serve", "play"):
            return
        aim = clamp(aim, LEFT + PADDLE_HALF, RIGHT - PADDLE_HALF)
        if mouse:
            self.paddle = aim
        else:
            shift = (aim - self.paddle) * -expm1(-dt / .085)
            self.paddle += clamp(shift, -1700 * dt, 1700 * dt)
        if self.state == "serve":
            self.x = self.paddle
            return

        old_x, old_y = self.x, self.y
        self.x += self.vx * dt
        self.y += self.vy * dt
        if self.x < LEFT + BALL_RADIUS or self.x > RIGHT - BALL_RADIUS:
            self.x = clamp(self.x, LEFT + BALL_RADIUS, RIGHT - BALL_RADIUS)
            self.vx = -self.vx
        if self.y < TOP + BALL_RADIUS:
            self.y = TOP + BALL_RADIUS
            self.vy = abs(self.vy)

        # Test the downward crossing of the paddle's top, including the ball radius.
        contact_y = PADDLE_Y - BALL_RADIUS
        if old_y <= contact_y < self.y:
            fraction = (contact_y - old_y) / (self.y - old_y)
            crossing_x = old_x + fraction * (self.x - old_x)
            offset = (crossing_x - self.paddle) / (PADDLE_HALF + BALL_RADIUS)
            if abs(offset) <= 1:
                self.y = contact_y
                speed = hypot(self.vx, self.vy)
                self.vx = speed * sin(offset * pi / 3)
                self.vy = -sqrt(speed ** 2 - self.vx ** 2)

        for index, (rect, _) in enumerate(self.bricks):
            if self.hit_brick(rect):
                del self.bricks[index]
                self.score += 100
                if not self.bricks:
                    self.state = "won"
                break

        if self.y - BALL_RADIUS > FLOOR:
            self.lives -= 1
            self.state = "serve" if self.lives else "lost"
            self.x, self.y = self.paddle, contact_y - 1

    def hit_brick(self, rect):
        # Reflect along the normal from the nearest point of the rectangle.
        # At 240 Hz the ball moves under 3 units per step, less than its radius.
        dx = self.x - clamp(self.x, rect.left(), rect.right())
        dy = self.y - clamp(self.y, rect.top(), rect.bottom())
        distance = hypot(dx, dy)
        if not 0 < distance < BALL_RADIUS:
            return False
        nx, ny = dx / distance, dy / distance
        inward = self.vx * nx + self.vy * ny
        if inward >= 0:
            return False
        self.x += (BALL_RADIUS - distance) * nx
        self.y += (BALL_RADIUS - distance) * ny
        vx, vy = self.vx - 2 * inward * nx, self.vy - 2 * inward * ny
        reflected_speed = hypot(vx, vy)
        speed = min(535, reflected_speed + 5)
        # Avoid almost horizontal trajectories that can linger over one row.
        if abs(vy) < .22 * reflected_speed:
            steeper_x = copysign(sqrt(1 - .22 ** 2), vx)
            steeper_y = copysign(.22, vy)
            if steeper_x * nx + steeper_y * ny > 0:
                vx, vy, reflected_speed = steeper_x, steeper_y, 1.
        self.vx, self.vy = vx * speed / reflected_speed, vy * speed / reflected_speed
        return True


class Arcade(QWidget):
    def __init__(self, owner, profile, blocks: bool, mouse: bool):
        super().__init__(owner, Qt.WindowType.Window)
        self.host = owner
        self.model = profile.get("model") if profile else None
        self.blocks, self.mouse = blocks, mouse
        self.title = "Разбивалка блоков" if blocks else "Сопровождение шарика"
        self.setWindowTitle(self.title)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(mouse)
        self.setCursor(Qt.CursorShape.ArrowCursor if mouse else Qt.CursorShape.BlankCursor)
        self.setMinimumSize(400, 280)
        self.resize(960, 640)

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.animate)
        self.closed = False
        self.training = False
        self.training_samples = []
        self.epoch = 0
        self.ball_frames = deque(maxlen=256)
        self.restart()

    def clear_gaze(self):
        self.gaze_x = self.gaze_t = self.distance = None

    def drop_gaze(self):
        if self.gaze_t is not None:
            self.losses += 1
        self.clear_gaze()

    def restart(self):
        self.paused = False
        self.training_samples.clear()
        self.epoch += 1
        self.ball_frames.clear()
        self.game = Breakout() if self.blocks else None
        self.x, self.y, self.vx, self.vy = WIDTH * .37, HEIGHT * .58, 252., -167.
        self.trail = deque(maxlen=13)
        self.trail_clock = 0.
        self.painted = deque(maxlen=96)
        self.near = self.measured = 0
        self.error_sum = 0.
        self.active_time = 0.
        self.losses = 0
        self.result_reported = False
        self.mouse_x = getattr(self,"mouse_x",WIDTH / 2)
        self.mouse_y = getattr(self,"mouse_y",None)
        self.warning = ""
        self.clear_gaze()
        self.last_sample = self.last_tick = monotonic()
        self.remainder = 0.
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self.last_tick = monotonic()
        self.timer.start()
        self.setFocus()

    def hideEvent(self, event):
        self.timer.stop()
        self.clear_gaze()
        self.epoch += 1
        self.painted.clear()
        self.ball_frames.clear()
        self.remainder = 0.
        super().hideEvent(event)

    def resizeEvent(self, event):
        self.clear_gaze()
        self.epoch += 1
        self.painted.clear()
        self.ball_frames.clear()
        super().resizeEvent(event)

    def closeEvent(self, event):
        if not self.closed:
            self.closed = True
            self.timer.stop()
            if self.host.stage is self:
                self.host.stage = None
            try:
                self.report_result()
            finally:
                try:
                    if self.training:
                        review = getattr(self.host, "review_game", None)
                        if callable(review):
                            self.hide()
                            review(self.training_samples)
                finally:
                    super().closeEvent(event)
        else:
            super().closeEvent(event)

    @staticmethod
    def format_time(seconds):
        seconds = max(0, int(seconds))
        return f"{seconds // 60}:{seconds % 60:02d}"

    def result_text(self, reason=None):
        if self.blocks:
            state = self.game.state
            if reason is None:
                reason = "Победа" if state == "won" else "Поражение" if state == "lost" else "Выход"
            lines = [f"{self.title} — {reason}",
                     f"Время активной игры: {self.format_time(self.active_time)}",
                     f"Счёт: {self.game.score}",
                     f"Блоки: разбито {BRICKS_TOTAL - len(self.game.bricks)} из {BRICKS_TOTAL}"
                     f" (осталось {len(self.game.bricks)})",
                     f"Жизни: {self.game.lives} из 3 (потеряно {3 - self.game.lives})"]
            if self.mouse:
                lines.append("Потери взгляда: 0 (режим мыши)")
            else:
                lines.append(f"Потери взгляда: {self.losses}")
            if self.training:
                return "\n".join([lines[0],"   •   ".join(lines[1:3]),"   •   ".join(lines[3:5]),
                                  lines[5],"Автоплатформа • очки не измеряют точность взгляда."])
            if self.mouse:
                benefit = ("тренирует зрительно-моторную координацию и точное ведение "
                           "платформы мышью.")
            else:
                benefit = ("тренирует удержание и точное перемещение платформы взглядом, "
                           "переключение внимания между мячом и платформой.")
            lines.append(f"Что даёт упражнение: {benefit}")
            if reason == "Победа":
                tip = ("Отличный результат: попробуйте очистить поле без пауз или с меньшим "
                       "числом потерь взгляда.")
            elif reason == "Поражение":
                tip = ("После потери мяча делайте короткую паузу и возвращайте платформу "
                       "под мяч заранее.")
            elif self.active_time < 15:
                tip = ("Сессия короткая: сыграйте хотя бы минуту, чтобы оценить устойчивость "
                       "сопровождения платформы.")
            elif self.losses >= 3:
                tip = ("Взгляд часто теряется: проверьте освещение и положение головы, затем "
                       "повторите короткую сессию.")
            elif self.game.lives < 3:
                tip = ("Старайтесь удерживать взгляд на платформе и заранее предугадывать "
                       "отскок мяча.")
            else:
                tip = ("Хороший темп: попробуйте сыграть ещё раз и улучшить точность движения "
                       "платформы.")
            lines.append(f"Рекомендация: {tip}")
            return "\n".join([lines[0],"   •   ".join(lines[1:3]),"   •   ".join(lines[3:5]),*lines[5:]])

        lines = [f"{self.title} — {reason or 'Выход'}",
                 f"Время активной игры: {self.format_time(self.active_time)}"]
        rate = self.near / self.measured if self.measured else None
        error = self.error_sum / self.measured if self.measured else None
        if rate is None:
            lines.extend(("Сопровождение: нет данных", "Ошибка: нет данных"))
        else:
            pixels = self.viewport()[2]*self.devicePixelRatioF()
            lines.extend((f"Сопровождение: {rate:.0%} ({self.near} из {self.measured}) в радиусе {NEAR_RADIUS*pixels:.0f} px",
                          f"Ошибка: {error*pixels:.1f} px в среднем"))
        if self.mouse and self.model is None:
            lines.append("Потери взгляда: 0 (режим мыши)")
            benefit = "тренирует плавное зрительно-моторное сопровождение движущейся цели мышью."
        else:
            lines.append(f"Потери взгляда: {self.losses}")
            if self.model is None:
                benefit = ("тренирует плавное сопровождение движущейся цели взглядом; "
                           "для численной оценки нужен сохранённый профиль.")
            else:
                benefit = ("тренирует плавное сопровождение движущейся цели взглядом и "
                           "устойчивость прогноза.")
        lines.append(f"Что даёт упражнение: {benefit}")
        if rate is None:
            if self.mouse:
                tip = "Подведите мышь к шарику и удерживайте её рядом несколько секунд, затем повторите."
            elif self.model is None:
                tip = "Для оценки сопровождения нужен сохранённый профиль взгляда; доступен режим мыши."
            else:
                tip = "Держите оба глаза в кадре и следите за шариком, чтобы накопить свежие прогнозы взгляда."
        elif rate >= .75 and error is not None and error <= NEAR_RADIUS:
            tip = "Хороший результат: повторите в том же темпе или перейдите к «Разбивалке блоков»."
        elif rate >= .5:
            tip = "Следите за шариком плавно, без рывков; через минуту отдыха повторите сессию."
        elif self.losses >= 3:
            tip = "Взгляд часто теряется: проверьте освещение и положение головы, затем повторите короткую сессию."
        else:
            tip = ("Начните с коротких сессий по 1–2 минуты и следите за центром шарика, "
                   "не отрывая взгляд от экрана.")
        lines.append(f"Рекомендация: {tip}")
        return "\n".join([lines[0],"   •   ".join(lines[1:3]),"   •   ".join(lines[3:5]),*lines[5:]])

    def report_result(self, reason=None):
        if self.result_reported:
            return None
        self.result_reported = True
        text = self.result_text(reason)
        callback = getattr(self.host, "game_result", None)
        if callable(callback):
            callback(text)
        return text

    def viewport(self):
        scale = min(self.width() / WIDTH, self.height() / HEIGHT)
        return (self.width() - WIDTH * scale) / 2, (self.height() - HEIGHT * scale) / 2, scale

    def scene_point(self, xy):
        screen = self.screen().geometry()
        point = self.mapFromGlobal(QPointF(screen.x() + xy[0] * screen.width(),
                                           screen.y() + xy[1] * screen.height()))
        left, top, scale = self.viewport()
        return (point.x() - left) / scale, (point.y() - top) / scale

    def screen_fraction(self, x, y):
        left, top, scale = self.viewport()
        point = self.mapToGlobal(QPointF(left + x * scale, top + y * scale))
        screen = self.screen().geometry()
        return ((point.x() - screen.x()) / screen.width(),
                (point.y() - screen.y()) / screen.height())

    def fresh_gaze(self, now):
        return self.gaze_t is not None and 0 <= now - self.gaze_t < FRESH_FOR

    def ball_at(self, t):
        """Position of the ball actually painted at t, in normalized screen coordinates."""
        target = t - TRAINING_DELAY
        if self.ball_frames:
            for frame_t, x, y, moving, epoch in reversed(self.ball_frames):
                if frame_t <= target:
                    if (epoch != self.epoch or not moving
                            or target - frame_t > TRAINING_MAX_GAP):
                        return None
                    return self.screen_fraction(x, y)
            return None
        # Tolerate manually seeded follow history in tests.
        for frame_t, x, y in reversed(self.painted):
            if frame_t <= target:
                if target - frame_t > TRAINING_MAX_GAP:
                    return None
                return self.screen_fraction(x, y)
        return None

    def collect_training(self, sample):
        if sample.features is None:
            return
        try:
            features = np.array(sample.features, dtype=float, copy=True)
        except (TypeError, ValueError):
            return
        if not np.isfinite(features).all():
            return
        target = self.ball_at(sample.t)
        if target is None:
            return
        self.training_samples.append((features, target))
        if len(self.training_samples) > TRAINING_LIMIT:
            del self.training_samples[:-TRAINING_LIMIT]

    def consume(self, s):
        if (self.closed or self.paused or self.model is None or self.blocks and self.mouse
                or not self.isVisible() or self.isMinimized()):
            return
        now = monotonic()
        if not self.last_sample < s.t <= now:
            return
        self.last_sample = s.t
        self.warning = ""
        if now - s.t >= FRESH_FOR or s.features is None:
            self.drop_gaze()
            return
        if "personal" in self.model:
            from .head import mismatch
            self.warning = mismatch(self.model,s.features)
            if self.warning:
                self.drop_gaze()
                return
        try:
            x, y = map(float, predict(self.model, s.features))
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError):
            self.drop_gaze()
            return
        if not (isfinite(x) and isfinite(y)) or not (-.5 <= x <= 1.5 and -.5 <= y <= 1.5):
            self.drop_gaze()
            return
        x, y = self.scene_point((x, y))
        self.gaze_x, self.gaze_t = x, s.t
        if self.training and not self.paused:
            self.collect_training(s)
        if not self.blocks:
            # Compare with what was drawn when the frame was captured, not with
            # the already advanced ball when Lab.poll dequeues the prediction.
            for t, bx, by in reversed(self.painted):
                if t <= s.t:
                    if s.t - t < .12:
                        self.distance = hypot(x - bx, y - by)
                        self.measured += 1
                        self.near += self.distance <= NEAR_RADIUS
                        self.error_sum += self.distance
                    break

    def animate(self):
        self.tick(monotonic())

    def tick(self, now):
        if self.closed or now <= self.last_tick:
            return
        dt = min(now - self.last_tick, MAX_DELTA)
        self.last_tick = now
        if self.isMinimized() or not self.isVisible():
            return
        fresh = self.fresh_gaze(now)
        if not self.mouse and not fresh:
            if not self.paused:
                self.drop_gaze()
        if (self.training and self.blocks and not self.paused and self.game.state == "serve"
                and (self.mouse or fresh)):
            self.game.serve()
            self.remainder = 0.
        if self.training and self.blocks:
            aim = self.game.x if (self.mouse or fresh) else None
        else:
            aim = self.mouse_x if self.mouse else self.gaze_x
        if self.paused or self.blocks and aim is None:
            self.remainder = 0.
        else:
            # Lab.poll and the local timer share this clock and accumulator.
            self.remainder += dt
            while self.remainder >= STEP:
                if self.blocks:
                    if self.game.state not in ("serve", "play"):
                        self.remainder = 0.
                        break
                    if self.training:
                        aim = self.game.training_aim()
                    playing = self.game.state == "play"
                    self.game.step(STEP, aim, self.mouse)
                    if playing:
                        self.active_time += STEP
                    if self.game.state in ("won", "lost"):
                        self.remainder = 0.
                        break
                else:
                    self.follow_step()
                    tracking = self.mouse_y is not None if self.mouse else self.fresh_gaze(now)
                    if tracking:
                        self.active_time += STEP
                self.remainder -= STEP
        if self.blocks and self.game.state in ("won", "lost"):
            self.report_result()
        self.update()

    def follow_step(self):
        if self.mouse and self.mouse_y is not None and self.model is None:
            self.distance = hypot(self.mouse_x-self.x,self.mouse_y-self.y)
            self.near += self.distance <= NEAR_RADIUS
            self.measured += 1
            self.error_sum += self.distance
        self.x += self.vx * STEP
        self.y += self.vy * STEP
        if self.x < LEFT + FOLLOW_RADIUS or self.x > RIGHT - FOLLOW_RADIUS:
            self.x = clamp(self.x, LEFT + FOLLOW_RADIUS, RIGHT - FOLLOW_RADIUS)
            self.vx = -self.vx
        if self.y < TOP + FOLLOW_RADIUS or self.y > FLOOR - FOLLOW_RADIUS:
            self.y = clamp(self.y, TOP + FOLLOW_RADIUS, FLOOR - FOLLOW_RADIUS)
            self.vy = -self.vy
        self.trail_clock += STEP
        if self.trail_clock >= 1 / 60:
            self.trail_clock -= 1 / 60
            self.trail.append((self.x, self.y))

    def toggle_pause(self):
        self.paused = not self.paused
        self.clear_gaze()
        self.epoch += 1
        self.painted.clear()
        self.ball_frames.clear()
        self.last_sample = self.last_tick = monotonic()
        self.remainder = 0.
        self.update()

    def serve(self):
        if self.game.state == "serve" and (self.mouse or self.fresh_gaze(monotonic())):
            if self.mouse:
                self.game.step(0., self.mouse_x, True)
            self.game.serve()
            self.last_tick = monotonic()
            self.remainder = 0.
            self.update()

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.close()
        elif not event.isAutoRepeat():
            if key == Qt.Key.Key_R or event.text().lower() == "к":
                self.restart()
            elif key == Qt.Key.Key_P or event.text().lower() == "з":
                self.toggle_pause()
            elif key == Qt.Key.Key_Space:
                if self.blocks and not self.paused and self.game.state == "serve":
                    self.serve()
                else:
                    self.toggle_pause()
            else:
                super().keyPressEvent(event)

    def mouseMoveEvent(self, event):
        if self.mouse:
            left, top, scale = self.viewport()
            self.mouse_x = (event.position().x() - left) / scale
            self.mouse_y = (event.position().y() - top) / scale

    def leaveEvent(self, event):
        if self.mouse:
            self.mouse_y = self.distance = None
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if self.blocks and self.mouse and event.button() == Qt.MouseButton.LeftButton:
            self.mouseMoveEvent(event)
            if not self.paused and self.game.state == "serve":
                self.serve()

    @staticmethod
    def label(p, rect, text, size, color, centered=False, bold=False):
        font = QFont(p.font())
        font.setPixelSize(size)
        font.setBold(bold)
        p.setFont(font)
        p.setPen(QColor(color))
        align = Qt.AlignmentFlag.AlignCenter if centered else Qt.AlignmentFlag.AlignVCenter
        p.drawText(rect, align, text)

    @staticmethod
    def glow(p, x, y, radius, color):
        center = QPointF(x, y)
        halo = QRadialGradient(center, radius * 2.4)
        glow = QColor(color)
        glow.setAlpha(96)
        halo.setColorAt(0, glow)
        glow.setAlpha(0)
        halo.setColorAt(1, glow)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(halo)
        p.drawEllipse(center, radius * 2.4, radius * 2.4)
        body = QRadialGradient(QPointF(x - radius * .3, y - radius * .4), radius * 1.45)
        body.setColorAt(0, QColor("#ffffff"))
        body.setColorAt(.38, QColor(color))
        body.setColorAt(1, QColor("#277cb0"))
        p.setBrush(body)
        p.drawEllipse(center, radius, radius)

    def draw_game(self, p, now):
        game = self.game
        p.setPen(Qt.PenStyle.NoPen)
        for rect, color in game.bricks:
            p.setBrush(QColor(color).darker(166))
            p.drawRoundedRect(rect, 5, 5)
            p.setBrush(QColor(color))
            p.drawRoundedRect(rect.adjusted(0, 0, 0, -4), 5, 5)
        paddle = QRectF(game.paddle - PADDLE_HALF, PADDLE_Y, 2 * PADDLE_HALF, 13)
        p.setBrush(QColor("#73e9bd"))
        p.drawRoundedRect(paddle, 6, 6)
        p.setBrush(QColor("#d4ffef"))
        p.drawRoundedRect(paddle.adjusted(7, 2, -7, -9), 2, 2)
        if game.state != "lost":
            self.glow(p, game.x, game.y, BALL_RADIUS, "#b2efff")
            if not self.paused and not self.isMinimized():
                self.painted.append((now, game.x, game.y))
                moving = game.state == "play" and self.fresh_gaze(now)
                self.ball_frames.append((now, game.x, game.y, moving, self.epoch))

    def draw_follow(self, p, now):
        p.setPen(Qt.PenStyle.NoPen)
        for i, (x, y) in enumerate(self.trail, 1):
            color = QColor("#77a9ff")
            color.setAlpha(i * 6)
            p.setBrush(color)
            radius = 3 + .7 * i
            p.drawEllipse(QPointF(x, y), radius, radius)
        if self.distance is not None and self.distance <= NEAR_RADIUS:
            p.setPen(QPen(QColor("#72dfb9"), 1.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(self.x, self.y), NEAR_RADIUS, NEAR_RADIUS)
        self.glow(p, self.x, self.y, FOLLOW_RADIUS, "#8deaff")
        if not self.paused and not self.isMinimized():
            self.painted.append((now, self.x, self.y))
            self.ball_frames.append((now, self.x, self.y, True, self.epoch))

    def draw_notice(self, p, title, detail):
        box = QRectF(179, 354, 602, 103)
        p.setPen(QPen(QColor("#395371"), 1))
        p.setBrush(QColor("#f2142137"))
        p.drawRoundedRect(box, 14, 14)
        self.label(p, QRectF(179, 367, 602, 39), title, 26, "#e9f8ff", True, True)
        self.label(p, QRectF(179, 407, 602, 32), detail, 17, "#b1c9df", True)

    def paintEvent(self, event):
        now = monotonic()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#090f1d"))
        left, top, scale = self.viewport()
        p.translate(left, top)
        p.scale(scale, scale)
        rect = QRectF(LEFT, TOP, RIGHT - LEFT, FLOOR - TOP)
        field = QLinearGradient(LEFT, TOP, RIGHT, FLOOR)
        field.setColorAt(0, QColor("#172941"))
        field.setColorAt(1, QColor("#0e172c"))
        p.setPen(QPen(QColor("#304661"), 1.2))
        p.setBrush(field)
        p.drawRoundedRect(rect, 14, 14)
        p.setPen(QPen(QColor("#263a53"), 1))
        p.drawPoints(DOTS)

        self.label(p, QRectF(LEFT, 15, 890, 39), self.title, 30, "#edfbff", bold=True)
        if self.training:
            badge = QRectF(674, 18, 250, 32)
            p.setPen(QPen(QColor("#ffb86c"), 1))
            p.setBrush(QColor("#2effb86c"))
            p.drawRoundedRect(badge, 10, 10)
            self.label(p, badge, "ОБУЧЕНИЕ • Esc — выход", 16, "#ffe1b0", True, True)
        if self.blocks:
            self.draw_game(p, now)
            control = "мышь" if self.mouse else "взгляд"
            if self.training:
                control = "авто • следите за мячом"
            stats = f"Очки: {self.game.score}     Жизни: {self.game.lives}     Платформа: {control}"
            footer = "Пробел — подача   •   P — пауза   •   R — рестарт   •   Esc — выход"
            if self.paused:
                self.draw_notice(p, "Пауза", "P или пробел — продолжить")
            elif self.game.state == "won":
                self.draw_notice(p, "Поле очищено!", "R — сыграть ещё раз")
            elif self.game.state == "lost":
                self.draw_notice(p, "Игра окончена", "R — начать заново")
            elif not self.mouse and not self.fresh_gaze(now):
                detail = ("Движение продолжится со свежим прогнозом" if self.model is not None
                          else "Для взгляда нужен сохранённый профиль. Доступен режим мыши.")
                self.draw_notice(p, "Ожидание взгляда", self.warning or detail)
            elif self.game.state == "serve" and not self.training:
                detail = "Пробел или щелчок — подача" if self.mouse else "Ведите платформу взглядом • пробел — подача"
                self.draw_notice(p, "Готовы к подаче?", detail)
        else:
            self.draw_follow(p, now)
            stats = "Следите за центром шарика"
            if self.mouse and self.model is None:
                stats += (f"   •   Мышь рядом: {self.near/self.measured:.0%} времени"
                          if self.measured else "   •   Подведите мышь к шарику")
            elif self.model is None:
                stats += "   •   Без профиля близость не измеряется"
            else:
                rate = f"{self.near / self.measured:.0%}" if self.measured else "—"
                stats += f"   •   Рядом: {rate} ({self.near}/{self.measured})"
                if not self.fresh_gaze(now):
                    stats += "   •   " + (self.warning or "Нет свежего взгляда")
            footer = "P / пробел — пауза   •   R — сброс   •   Esc — выход"
            if self.paused:
                self.draw_notice(p, "Пауза", "P или пробел — продолжить")
        self.label(p, QRectF(LEFT, 55, 890, 26), stats, 18, "#b3cbe3")
        self.label(p, QRectF(LEFT, 595, 890, 29), footer, 16, "#9aafca")
