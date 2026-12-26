"""Explicit, one-shot delivery to a selected foreground window."""

from __future__ import annotations

import ctypes
import ctypes.util
from ctypes import wintypes
from dataclasses import dataclass
import math
import os
import shutil
import subprocess
import sys
import time

from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtGui import QGuiApplication


@dataclass(frozen=True)
class Window:
    handle: int
    process: int
    title: str

    def matches(self, other: Window | None) -> bool:
        return (
            other is not None and (self.handle, self.process, self.title)
            == (other.handle, other.process, other.title)
        )


class _KeyboardInput(ctypes.Structure):
    _fields_ = [
        ("virtual_key", wintypes.WORD),
        ("scan", wintypes.WORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("extra_info", ctypes.c_size_t),
    ]


class _MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("data", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("extra_info", ctypes.c_size_t),
    ]


class _InputData(ctypes.Union):
    _fields_ = [("keyboard", _KeyboardInput), ("mouse", _MouseInput)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("data", _InputData)]


class WindowsInput:
    label = "Отправить в окно"

    def __init__(self) -> None:
        self.api = ctypes.WinDLL("user32", use_last_error=True)
        self.api.GetForegroundWindow.restype = wintypes.HWND
        self.api.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.api.GetWindowThreadProcessId.restype = wintypes.DWORD
        self.api.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self.api.GetWindowTextW.restype = ctypes.c_int
        self.api.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self.api.GetAsyncKeyState.restype = ctypes.c_short
        self.api.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int]
        self.api.SendInput.restype = wintypes.UINT

    def foreground(self) -> Window | None:
        handle = self.api.GetForegroundWindow()
        if not handle:
            return None
        process = wintypes.DWORD()
        self.api.GetWindowThreadProcessId(handle, ctypes.byref(process))
        if not process.value:
            return None
        title = ctypes.create_unicode_buffer(160)
        self.api.GetWindowTextW(handle, title, len(title))
        return Window(handle, process.value, title.value)

    def escape_pressed(self) -> bool:
        return bool(self.api.GetAsyncKeyState(0x1B) & 0x8000)

    def send(self, value: str, target: Window) -> None:
        units = value.encode("utf-16-le")
        events = (_Input * len(units))()
        for offset in range(0, len(units), 2):
            # KEYEVENTF_UNICODE down/up for each UTF-16 code unit. The input
            # union includes MOUSEINPUT to preserve SendInput's native ABI.
            scan = int.from_bytes(units[offset:offset + 2], "little")
            for index, flags in ((offset, 0x0004), (offset + 1, 0x0006)):
                events[index].type = 1  # INPUT_KEYBOARD
                events[index].data.keyboard = _KeyboardInput(0, scan, flags, 0, 0)
        modifiers = (0x10, 0x11, 0x12, 0x5B, 0x5C)
        if any(self.api.GetAsyncKeyState(key) & 0x8000 for key in modifiers):
            raise RuntimeError("Отпусти клавиши Shift, Ctrl, Alt и Win.")
        if self.escape_pressed() or not target.matches(self.foreground()):
            raise RuntimeError("Отправка отменена. Активное окно изменилось или нажат Esc.")
        count = self.api.SendInput(len(events), events, ctypes.sizeof(_Input))
        if count != len(events):
            raise RuntimeError("Windows передала только часть событий или заблокировала ввод. Проверь текст в окне.")


class X11Input:
    label = "Скопировать и вставить"

    def __init__(self, xdotool: str) -> None:
        self.xdotool = xdotool
        library = ctypes.util.find_library("X11")
        if not library:
            raise OSError("libX11 unavailable")
        self.api = ctypes.CDLL(library)
        self.api.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self.api.XOpenDisplay.restype = ctypes.c_void_p
        self.api.XCloseDisplay.argtypes = [ctypes.c_void_p]
        self.api.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.api.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self.api.XKeysymToKeycode.restype = ctypes.c_ubyte
        self.display = self.api.XOpenDisplay(None)
        if not self.display:
            raise OSError("X11 display unavailable")
        self.escape = self.api.XKeysymToKeycode(self.display, 0xFF1B)
        # Shift, Control, Alt, and Super, left and right.
        modifier_symbols = (0xFFE1, 0xFFE2, 0xFFE3, 0xFFE4, 0xFFE9, 0xFFEA, 0xFFEB, 0xFFEC)
        self.modifiers = tuple(self.api.XKeysymToKeycode(self.display, symbol) for symbol in modifier_symbols)

    def close(self) -> None:
        if self.display:
            self.api.XCloseDisplay(self.display)
            self.display = None

    def _active_keys(self) -> bytes:
        keys = ctypes.create_string_buffer(32)
        self.api.XQueryKeymap(self.display, keys)
        return keys.raw

    @staticmethod
    def _pressed(keys: bytes, code: int) -> bool:
        return code > 0 and bool(keys[code // 8] & (1 << (code % 8)))

    def escape_pressed(self) -> bool:
        return self._pressed(self._active_keys(), self.escape)

    def _run(self, *args: str) -> str:
        result = subprocess.run(
            [self.xdotool, *args], capture_output=True, check=True, timeout=1.0,
            encoding="utf-8", errors="replace",
        )
        return result.stdout.strip()

    def foreground(self) -> Window | None:
        try:
            handle = int(self._run("getactivewindow"))
            process = int(self._run("getwindowpid", str(handle)))
            title = self._run("getwindowname", str(handle))[:160]
            return Window(handle, process, title) if handle > 0 and process > 0 else None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def send(self, value: str, target: Window) -> None:
        if not target.matches(self.foreground()):
            raise RuntimeError("Активное окно изменилось.")
        clipboard = QGuiApplication.clipboard()
        clipboard.setText(value)
        keys = self._active_keys()
        if self._pressed(keys, self.escape) or any(self._pressed(keys, code) for code in self.modifiers):
            raise RuntimeError("Комбинация отменена. Текст в буфере обмена.")
        try:
            # Static arguments keep draft content out of the process command line.
            if (int(self._run("getactivewindow")) != target.handle or not clipboard.ownsClipboard()
                    or self.escape_pressed()):
                raise RuntimeError("Окно или буфер обмена изменились.")
            self._run("key", "ctrl+v")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise RuntimeError("Не удалось вставить текст. Он скопирован в буфер обмена.") from error


def system_input() -> WindowsInput | X11Input | None:
    platform = QGuiApplication.platformName().casefold()
    if platform in {"offscreen", "minimal"}:
        return None
    try:
        if sys.platform == "win32":
            return WindowsInput()
        wayland = os.environ.get("XDG_SESSION_TYPE", "").casefold() == "wayland" or os.environ.get("WAYLAND_DISPLAY")
        if sys.platform.startswith("linux") and platform == "xcb" and not wayland:
            xdotool = shutil.which("xdotool")
            if xdotool:
                # X11 I/O errors can terminate clients when DISPLAY is lost.
                return X11Input(xdotool)
    except OSError:
        return None
    return None


class ExternalInput(QObject):
    status_changed = pyqtSignal(str)
    state_changed = pyqtSignal()
    MAX_LENGTH = 1000

    def __init__(self, backend: WindowsInput | X11Input | None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.backend = backend
        self.enabled = backend is not None
        self.target: Window | None = None
        self.deadline = 0.0
        self.pin_expires = 0.0
        self.phase = ""
        self.pending_text = ""
        self.last_remaining = 0
        self.timer = QTimer(self)
        self.timer.setInterval(45)
        self.timer.timeout.connect(self._tick)
        if parent is not None and isinstance(backend, X11Input):
            parent.destroyed.connect(backend.close)

    def _begin(self, phase: str, seconds: int) -> None:
        self.phase = phase
        self.deadline = time.monotonic() + seconds
        self.last_remaining = -1
        self.timer.start()
        self._tick()
        self.state_changed.emit()

    def pin(self) -> None:
        if self.enabled and not self.phase:
            self.target = None
            self._begin("pin", 5)

    def send(self, value: str) -> None:
        if not self.enabled or self.phase or self.target is None:
            return
        if time.monotonic() >= self.pin_expires:
            self.stop("Срок выбора окна истёк. Выбери его снова.")
            return
        if (
            not value.strip()
            or len(value) > self.MAX_LENGTH
            or any(not character.isprintable() for character in value)
        ):
            self.status_changed.emit("В окно можно отправить одну строку до 1000 символов. Для остального используй «Копировать».")
            return
        self.pending_text = value
        self._begin("send", 4)

    def stop(self, message: str = "Ввод в другое окно отключён.") -> None:
        self.deadline = self.pin_expires = 0.0
        self.phase = self.pending_text = ""
        self.target = None
        self.timer.stop()
        self.status_changed.emit(message)
        self.state_changed.emit()

    def _tick(self) -> None:
        if self.backend is None:
            return
        now = time.monotonic()
        if self.backend.escape_pressed():
            self.stop("Отменено клавишей Esc.")
            return
        if not self.phase:
            if now >= self.pin_expires:
                self.stop("Срок выбора окна истёк. Выбери его снова.")
            return
        remaining = math.ceil(self.deadline - now)
        if remaining > 0:
            if remaining != self.last_remaining:
                name = (self.target.title or "выбранное окно") if self.target else "нужное окно"
                self.status_changed.emit(f"Переключись в «{name}» за {remaining} с · Esc отменяет")
                self.last_remaining = remaining
            return
        if self.phase == "pin":
            target = self.backend.foreground()
            if target is None or target.process == os.getpid():
                self.stop("Другое окно не выбрано.")
                return
            self.target, self.phase = target, ""
            self.pin_expires = now + 120
            self.status_changed.emit(f"Окно «{target.title or 'без названия'}» выбрано на 2 минуты.")
            self.state_changed.emit()
            return
        target, value = self.target, self.pending_text
        # Clear armed state before any send, including on errors. Never retry
        # silently because the destination might already have part of the text.
        self.stop("")
        if target is None:
            return
        try:
            self.backend.send(value, target)
        except (RuntimeError, ValueError, OSError) as error:
            self.status_changed.emit(str(error))
            return
        self.status_changed.emit("События ввода переданы в выбранное окно.")
