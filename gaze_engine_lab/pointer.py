"""Опциональное управление курсором из цикла GUI, в физических пикселях."""

import ctypes
import sys
from ctypes import wintypes
from math import hypot, isfinite
from operator import index
from time import monotonic


_FRESH_FOR = 0.30
_STOP_AFTER = 1.5
_MOVE_INTERVAL = 1 / 30
_DEAD_ZONE = 6
_SPEED = 900
_MAX_STEP = 32


class _WindowsPointer:
    def __init__(self):
        if sys.platform != "win32":
            raise OSError("Управление курсором доступно только в Windows")
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._get = user32.GetPhysicalCursorPos
        self._get.argtypes = [ctypes.POINTER(wintypes.POINT)]
        self._get.restype = wintypes.BOOL
        self._set = user32.SetPhysicalCursorPos
        self._set.argtypes = [ctypes.c_int, ctypes.c_int]
        self._set.restype = wintypes.BOOL
        self._key = user32.GetAsyncKeyState
        self._key.argtypes = [ctypes.c_int]
        self._key.restype = ctypes.c_short
        self._mouse = user32.mouse_event
        self._mouse.argtypes = [wintypes.DWORD] * 4 + [ctypes.c_size_t]
        self._mouse.restype = None

    def click(self):
        if self.mouse_down() or self.stop_key(recent=True) or any(
                self._key(k) & 0x8000 for k in (16, 17, 18, 91, 92)):
            raise OSError("Ввод перехвачен пользователем")
        self._mouse(0x0002 | 0x0004, 0, 0, 0, 0)

    def position(self):
        point = wintypes.POINT()
        if not self._get(ctypes.byref(point)):
            raise ctypes.WinError(ctypes.get_last_error())
        return point.x, point.y

    def move(self, x, y):
        if not self._set(x, y):
            raise ctypes.WinError(ctypes.get_last_error())

    def stop_key(self, *, recent):
        esc = self._key(0x1B)
        f8 = self._key(0x77)
        # Старший бит — клавиша сейчас нажата. Младший может помочь заметить
        # короткое нажатие между опросами, но Windows не гарантирует его доставку.
        mask = 0x8001 if recent else 0x8000
        if esc & mask:
            return "Esc"
        if f8 & mask:
            return "F8"
        return None

    def mouse_down(self):
        return any(self._key(key) & 0x8000 for key in (0x01, 0x02, 0x04, 0x05, 0x06))


class Pointer:
    """Передавайте update(t, xy) для нового кадра, tick(now) — в каждом цикле GUI.

    t и now используют часы time.monotonic(). Координаты xy нормализованы
    относительно rect=(x, y, w, h). start() возвращает True при успешном старте.
    """

    def __init__(self, rect, *, backend=None, drive=None):
        self._x, self._y, self._w, self._h = map(index, rect)
        if self._w <= 0 or self._h <= 0:
            raise ValueError("Ширина и высота экрана должны быть положительными")
        self._backend = backend
        self.drive = drive
        self.active = False
        self.reason = "Управление курсором выключено"

    def start(self):
        if self.active:
            return True
        try:
            if self._backend is None:
                self._backend = _WindowsPointer()
        except (OSError, AttributeError) as error:
            self.stop(f"Управление курсором недоступно: {error}")
            return False
        try:
            key = self._backend.stop_key(recent=False)
            if key:
                self.stop(f"Нажата клавиша {key}")
                return False
            if self._backend.mouse_down():
                self.stop("Нажата кнопка мыши")
                return False
            x, y = self._backend.position()
        except OSError:
            self.stop("Windows не отвечает на запрос состояния курсора")
            return False
        if not (self._x <= x < self._x + self._w and self._y <= y < self._y + self._h):
            self.stop("Курсор находится за пределами выбранного экрана")
            return False
        self._expected = x, y
        if self.drive:
            self.drive.start(((x-self._x)/max(1,self._w-1), (y-self._y)/max(1,self._h-1)))
            self._hold_radius = getattr(getattr(self.drive,"steer",None),"hold_radius",0)
            if self._hold_radius:
                # The arming gesture must still be a look at screen center.
                self.drive.steer.hold_radius = 0
            self._deadline = monotonic() + 60
            self._neutral_since = None
            self._armed = False
        self._target = None
        self._last_frame = self._last_prediction = self._last_move = self._last_tick = (
            monotonic()
        )
        self.active = True
        self.reason = "Ожидание прогноза взгляда"
        return True

    def stop(self, reason="Управление курсором выключено"):
        self.active = False
        self._target = None
        self.reason = reason

    def update(self, t, xy):
        if not self.active:
            return
        now = monotonic()
        if now - self._last_prediction >= _STOP_AFTER:
            self.stop("Прогноз взгляда потерян")
            return
        if not self._last_frame < t <= now:
            return
        self._last_frame = t
        self._target = None
        self.reason = "Ожидание свежего прогноза взгляда"
        if xy is None or now - t >= _FRESH_FOR:
            return
        try:
            x, y = map(float, xy)
        except (TypeError, ValueError, OverflowError):
            return
        if not (isfinite(x) and isfinite(y)):
            return
        self._last_prediction = t
        if not (0 <= x <= 1 and 0 <= y <= 1):
            self.reason = "Прогноз взгляда за пределами экрана"
            return
        self._target = (
            self._x + round(x * (self._w - 1)),
            self._y + round(y * (self._h - 1)),
        )
        self.reason = "Управление взглядом включено"

    def tick(self, now):
        if not self.active:
            return
        try:
            key = self._backend.stop_key(recent=True)
            if key:
                self.stop(f"Аварийная остановка: {key}")
                return
            if self._backend.mouse_down():
                self.stop("Ручное управление: нажата кнопка мыши")
                return
            position = self._backend.position()
            if position != self._expected:
                self.stop("Ручное управление: курсор перемещён мышью")
                return
            self._advance(now, position)
        except OSError:
            self.stop("Windows не удалось прочитать или переместить курсор")

    def _advance(self, now, position):
        if not isfinite(now) or now < self._last_tick:
            return
        self._last_tick = now
        if self.drive:
            if now >= self._deadline or now - self.drive.last_valid >= _STOP_AFTER:
                self.stop("Проба завершена" if now >= self._deadline else "Взгляд потерян")
                return
            point = self.drive.tick(now)
            self.reason = f"По направлению • {self.drive.status} • ещё {int(self._deadline-now)} с"
            if not self._armed:
                self.drive.take_click(now)
                self.reason = "Смотрите в центр полсекунды, чтобы начать • Esc / F8 — стоп"
                if self.drive.status != "Центр":
                    self._neutral_since = None
                elif self._neutral_since is None:
                    self._neutral_since = now
                elif now-self._neutral_since >= .5:
                    self._armed = True
                    self.drive.start(((position[0]-self._x)/max(1,self._w-1),
                                      (position[1]-self._y)/max(1,self._h-1)))
                    if self._hold_radius:
                        self.drive.steer.hold_radius = self._hold_radius
                return
            self._target = (self._x + round(point[0]*(self._w-1)),
                            self._y + round(point[1]*(self._h-1)))
            lag = hypot(self._target[0]-position[0], self._target[1]-position[1])
            if self.drive.take_click(now) and not self.drive.moving and self.drive.status == "Центр":
                if (lag > 12 or self._backend.position()!=position or self._backend.mouse_down()
                        or self._backend.stop_key(recent=True)):
                    self.stop("Клик отменён: проверьте положение курсора и мышь")
                    return
                self._backend.click()
                return
            if not self.drive.moving or now - self._last_move < _MOVE_INTERVAL:
                return
            if lag > 100:
                self.stop("Курсор отстал от указателя")
                return
            self._last_prediction = self.drive.last_valid
        if now - self._last_prediction >= _STOP_AFTER:
            self.stop("Прогноз взгляда потерян")
            return
        if self._target is None:
            return
        if now - self._last_prediction >= _FRESH_FOR:
            self._target = None
            self.reason = "Ожидание свежего прогноза взгляда"
            return
        if now < self._last_prediction or now - self._last_move < _MOVE_INTERVAL:
            return
        x, y = position
        dx, dy = self._target[0] - x, self._target[1] - y
        distance = hypot(dx, dy)
        if distance <= _DEAD_ZONE:
            return
        step = min(1.0, _MAX_STEP / distance, _SPEED * (now - self._last_move) / distance)
        next_position = (x + int(dx * step), y + int(dy * step))
        self._backend.move(*next_position)
        self._expected = next_position
        self._last_move = now
