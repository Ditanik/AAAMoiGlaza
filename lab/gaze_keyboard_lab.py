"""Лаборатория gaze-клавиатур: тестирование ЧУЖИХ открытых способов ввода взглядом.

Ветка lab/gaze-keyboard-lab репозитория Ditanik/AAAMoiGlaza.
Исследование решений — docs/gaze-keyboard-research.md (ветка analytics/gaze-keyboard-market).

Зачем: сравнить чужие способы набора текста взглядом «вживую» — у каждого свой
способ оценки взгляда/активации, свои плюсы и минусы. Программа показывает
выпадающий список доступных способов, открывает камеру и виртуальную
клавиатуру; способ выбирается мышью.

Способы (все — чужие открытые подходы, закрытые продукты не копировались):
  eyegestures  — библиотека eyeGestures v4 (GPL-3.0), калибровка движущейся целью
  mp_ridge     — MediaPipe Iris + ridge-регрессия, калибровка по 9 точкам
                 (типовой открытый hobby-подход)
  directions   — GazeTracking-стиль (MIT): дискретные направления радужки
  blink_scan   — классика AAC: row-column scanning, выбор морганием
  webgazer     — WebGazer.js (GPLv3): страница в браузере, калибровка кликами

Запуск:
  python lab/gaze_keyboard_lab.py                 # окно + выпадающий список
  python lab/gaze_keyboard_lab.py --list          # какие способы доступны
  python lab/gaze_keyboard_lab.py --probe         # прогон каждого способа по 30 кадров
  python lab/gaze_keyboard_lab.py --autotest      # без камеры: dwell нажимает «а»
  python lab/gaze_keyboard_lab.py --camera 1      # камера по индексу

Камера: cv2.CAP_DSHOW (на этой машине MSMF открывает LifeCam до 47 с и
после быстрого переоткрытия даёт чёрные кадры — проверено 2026-12-03).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from PyQt6.QtCore import QPoint, QRect, Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (QApplication, QComboBox, QHBoxLayout, QLabel,
                             QMainWindow, QMessageBox, QPlainTextEdit,
                             QPushButton, QSpinBox, QVBoxLayout, QWidget)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import methods as M  # noqa: E402

LAB_DIR = Path(__file__).resolve().parent
CONFIG_PATH = LAB_DIR / "lab_config.json"
CALIB_PATH = LAB_DIR / "lab_calibration.json"

RU_ROWS = [list("йцукенгшщзхъ"), list("фывапролджэ"), list("ячсмитьбюё")]


def load_config() -> dict:
    cfg = {"dwell_ms": 800, "scan_ms": 900, "ear_thr": 0.20,
           "dir_thr": 0.16, "cam_index": None}
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    return cfg


def save_config(cfg: dict) -> None:
    try:
        CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=1),
                               encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Виджеты клавиатуры (упрощённый аналог keyboard_widget.py — независимый код)
# ---------------------------------------------------------------------------

class KeyButton(QWidget):
    def __init__(self, key_id: str, label: str, kind: str = "char",
                 stretch: int = 1, parent=None) -> None:
        super().__init__(parent)
        self.key_id = key_id
        self.kind = kind                    # char | space | service
        self.base_label = label
        self.label = label
        self.stretch = stretch
        self.progress = 0.0
        self.flash = 0
        self.highlight = 0.0                # подсветка (сканирование/навигация)
        self._font = QFont("Segoe UI", 26)
        self._font.setBold(True)
        self.setMinimumSize(56, 56)
        self.setCursor(Qt.CursorShape.BlankCursor)

    def enter_key(self) -> None:
        self.flash = 160
        self.progress = 1.0
        self.update()

    def tick(self, dt_ms: int) -> None:
        changed = False
        if self.flash > 0:
            self.flash = max(0, self.flash - dt_ms)
            changed = True
            if self.flash == 0 and self.progress >= 1.0:
                self.progress = 0.0
        elif self.progress > 0:
            self.progress = max(0.0, self.progress - dt_ms / 900.0)
            changed = True
        if changed:
            self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.rect().adjusted(3, 3, -3, -3)
        if self.flash > 0:
            bg = QColor("#4caf50")
        elif self.kind == "service":
            bg = QColor("#2b2b38")
        else:
            bg = QColor("#26262f")
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(r, 12, 12)
        if self.highlight > 0.01:
            p.setPen(QPen(QColor(255, 190, 60), 4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(r, 12, 12)
        if 0.0 < self.progress < 1.0 and self.flash == 0:
            fw = int(r.width() * self.progress)
            fill = r.adjusted(0, 0, -(r.width() - fw), 0)
            p.setBrush(QColor(46, 204, 113, 165))
            p.drawRoundedRect(fill, 12, 12)
        p.setPen(QColor("#f2f2f5"))
        p.setFont(self._font)
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.label)


class KeyboardWidget(QWidget):
    """ЙЦУКЕН + сервисная строка. rows — списки клавиш для сканирования."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.rows: list[list[KeyButton]] = []
        self.by_id: dict[str, KeyButton] = {}
        self.upper = False
        self._build()

    def _mk(self, row: QHBoxLayout, key_id: str, label: str, kind: str = "char",
            stretch: int = 1) -> KeyButton:
        b = KeyButton(key_id, label, kind=kind, stretch=stretch)
        row.addWidget(b, stretch)
        self.rows[-1].append(b)
        self.by_id[key_id] = b
        return b

    def _build(self) -> None:
        v = QVBoxLayout(self)
        v.setSpacing(6)
        v.setContentsMargins(8, 8, 8, 8)
        for ri, letters in enumerate(RU_ROWS):
            self.rows.append([])
            h = QHBoxLayout()
            h.setSpacing(6)
            pad = (0, 1, 2)[ri]
            h.addStretch(pad)
            for ch in letters:
                self._mk(h, ch, ch)
            h.addStretch(2 - pad)
            v.addLayout(h, 1)
        self.rows.append([])
        h = QHBoxLayout()
        h.setSpacing(6)
        self._mk(h, "digits", "123", kind="service", stretch=2)
        for ch in "1234567890":
            self._mk(h, ch, ch)
        self._mk(h, "back", "⌫", kind="service", stretch=2)
        v.addLayout(h, 1)
        self.rows.append([])
        h = QHBoxLayout()
        h.setSpacing(6)
        self._mk(h, "upper", "⇧", kind="service")
        self._mk(h, "space", "ПРОБЕЛ", kind="space", stretch=4)
        self._mk(h, "comma", ",")
        self._mk(h, "dot", ".")
        self._mk(h, "copy", "КОПИРОВАТЬ", kind="service", stretch=2)
        self._mk(h, "clear", "ОЧИСТИТЬ", kind="service", stretch=2)
        v.addLayout(h, 1)

    def set_upper(self, up: bool) -> None:
        self.upper = up
        for row in self.rows:
            for b in row:
                if b.kind == "char":
                    b.label = b.base_label.upper() if up else b.base_label
                    b.update()

    def all_keys(self) -> list[KeyButton]:
        return [b for row in self.rows for b in row]


class CursorOverlay(QWidget):
    """Прозрачный слой на всё окно: курсор взгляда, цель калибровки, подсветка."""

    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.gaze = None            # (x, y) в координатах окна
        self.calib_point = None     # (x, y) цель калибровки
        self.scan_rect = None       # прямоугольник подсветки сканирования
        self.nav_rect = None        # прямоугольник подсветки навигации
        self.hint = None            # строка-подсказка сверху

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.scan_rect is not None:
            p.setPen(QPen(QColor(80, 200, 255, 220), 5))
            p.setBrush(QColor(80, 200, 255, 40))
            p.drawRoundedRect(self.scan_rect, 12, 12)
        if self.nav_rect is not None:
            p.setPen(QPen(QColor(255, 190, 60, 230), 5))
            p.setBrush(QColor(255, 190, 60, 40))
            p.drawRoundedRect(self.nav_rect, 12, 12)
        if self.calib_point is not None:
            x, y = self.calib_point
            p.setPen(QPen(QColor("#ff9800"), 4))
            p.setBrush(QColor("#ff9800"))
            p.drawEllipse(QPoint(int(x), int(y)), 14, 14)
        if self.gaze is not None:
            x, y = self.gaze
            p.setPen(QPen(QColor("#ffd54f"), 4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPoint(int(x), int(y)), 22, 22)
        if self.hint:
            p.setPen(QColor("#ffd54f"))
            p.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
            p.drawText(self.rect().adjusted(0, 6, 0, 0),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, self.hint)


# ---------------------------------------------------------------------------
# Поток камеры: захват + обработка бэкендом способа (всё в одном потоке)
# ---------------------------------------------------------------------------

class CameraThread(QThread):
    payload = pyqtSignal(dict)
    status = pyqtSignal(str)

    def __init__(self, backend, cam_index=None) -> None:
        super().__init__()
        self.backend = backend
        self.cam_index = cam_index
        self._stop = False

    def _open_camera(self):
        candidates = ([self.cam_index] if self.cam_index is not None
                      else list(range(4)))
        # DSHOW — быстрый на этой машине; MSMF — запасной (медленно открывается,
        # но живой; после быстрого переоткрытия может дать чёрные кадры)
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
            for i in candidates:
                cap = cv2.VideoCapture(int(i), backend)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                if not cap.isOpened():
                    cap.release()
                    continue
                good = 0
                for _ in range(10):
                    ok, fr = cap.read()
                    if ok and fr is not None and float(fr.mean()) > 8.0:
                        good += 1
                if good >= 5:
                    name = "DSHOW" if backend == cv2.CAP_DSHOW else "MSMF"
                    self.status.emit(f"камера {i} ({name})")
                    return cap
                cap.release()
        return None

    def run(self) -> None:
        self.backend.start()
        cap = self._open_camera()
        if cap is None:
            self.status.emit("camfail")
            self.backend.stop()
            return
        t0 = time.time()
        n = 0
        fps_t = t0
        fps = 0.0
        while not self._stop:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.03)
                continue
            ts = (time.time() - t0) * 1000.0
            try:
                ev = self.backend.process_frame(frame, ts)
            except Exception as e:  # noqa: BLE001
                ev = {"type": "error", "msg": str(e)[:180]}
            if ev:
                n += 1
                if time.time() - fps_t >= 1.0:
                    fps = n / (time.time() - fps_t)
                    n, fps_t = 0, time.time()
                ev["fps"] = round(fps, 1)
                self.payload.emit(ev)
        cap.release()
        self.backend.stop()

    def stop(self) -> None:
        self._stop = True
        self.wait(4000)


# ---------------------------------------------------------------------------
# Главное окно лаборатории
# ---------------------------------------------------------------------------

CAL_PTS = [(0.5, 0.08), (0.5, 0.92), (0.08, 0.5), (0.92, 0.5),
           (0.08, 0.08), (0.92, 0.08), (0.08, 0.92), (0.92, 0.92), (0.5, 0.5)]

DIGIT_ROWS = [list("1234567890"), list(".,!?:;-()"), list("+×=/№@%*")]


class LabWindow(QMainWindow):
    def __init__(self, cfg: dict, cam_index=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.cam_index = cam_index if cam_index is not None else cfg.get("cam_index")
        self.setWindowTitle("АААМоиГлаза — лаборатория чужих способов (gaze-клавиатуры)")
        self._thread = None
        self._backend = None
        self._method_cls = None
        self._dwell_key = None
        self._dwell_ms = 0.0
        self._last_t = time.time()
        self._ema = None
        # навигация направлениями
        self._nav_rc = (1, 5)
        self._nav_center_t = 0.0
        self._dir_held = None
        self._dir_last_move = 0.0
        # сканирование
        self._scan_stage = "row"
        self._scan_rc = (0, 0)
        self._scan_pause_until = 0.0
        self._scan_last_t = time.time()
        # калибровка mp_ridge
        self._calibrating = False
        self._cal_idx = 0
        self._autotest = False
        self._digit_layer = False
        self.spins = {}

        central = QWidget()
        self.setCentralWidget(central)
        v = QVBoxLayout(central)
        v.setSpacing(6)

        top = QHBoxLayout()
        top.addWidget(QLabel("Способ:"))
        self.combo = QComboBox()
        self.combo.setMinimumWidth(420)
        self._avail = {row["cls"]: row for row in M.method_availability()}
        for cls in M.ALL_METHODS:
            row = self._avail[cls]
            label = cls.title if row["ok"] else f"{cls.title}  — недоступно ({row['note']})"
            self.combo.addItem(label, userData=cls)
        top.addWidget(self.combo, 1)
        self.btn_start = QPushButton("Старт")
        self.btn_stop = QPushButton("Стоп")
        self.btn_recal = QPushButton("Перекалибровать")
        for b in (self.btn_start, self.btn_stop, self.btn_recal):
            top.addWidget(b)
        v.addLayout(top)

        row2 = QHBoxLayout()
        for text, key, lo, hi, stp in (
                ("Удерж, мс", "dwell_ms", 400, 2000, 100),
                ("Скан, мс", "scan_ms", 300, 2000, 100),
                ("EAR×100", "ear_thr_x100", 10, 30, 1),
                ("Напр.×100", "dir_thr_x100", 8, 30, 1)):
            row2.addWidget(QLabel(text))
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(stp)
            if key.endswith("_x100"):
                sp.setValue(int(round(cfg[key[:-5]] * 100)))
            else:
                sp.setValue(int(cfg[key]))
            sp.valueChanged.connect(self._on_spin)
            sp.setToolTip({"dwell_ms": "время удержания взгляда для нажатия",
                           "scan_ms": "такт сканирования (blink-способ)",
                           "ear_thr_x100": "порог закрытия глаза (EAR×100)",
                           "dir_thr_x100": "порог направления (GazeTracking-стиль)"}[key])
            self.spins[key] = sp
            row2.addWidget(sp)
        self.status = QLabel("выберите способ и нажмите «Старт»")
        row2.addWidget(self.status, 1)
        v.addLayout(row2)

        self.text_box = QPlainTextEdit()
        self.text_box.setReadOnly(True)
        self.text_box.setMaximumHeight(84)
        self.text_box.setPlaceholderText("Набранный текст…")
        v.addWidget(self.text_box)

        self.keyboard = KeyboardWidget()
        v.addWidget(self.keyboard, 1)

        self.overlay = CursorOverlay(central)
        central.resizeEvent = self._central_resized  # type: ignore[method-assign]
        self.overlay.setGeometry(central.rect())
        self.overlay.raise_()

        self.combo.currentIndexChanged.connect(self._on_combo)
        self.btn_start.clicked.connect(self._start_method)
        self.btn_stop.clicked.connect(self._stop_camera)
        self.btn_recal.clicked.connect(self._recalibrate)

        self._tick = QTimer(self)
        self._tick.timeout.connect(self._on_tick)
        self._tick.start(60)

    # -- служебное -----------------------------------------------------------

    def _central_resized(self, ev) -> None:
        QWidget.resizeEvent(self.centralWidget(), ev)
        self.overlay.setGeometry(self.centralWidget().rect())
        self.overlay.raise_()

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key.Key_Escape:
            self.close()
        super().keyPressEvent(ev)

    def closeEvent(self, ev) -> None:
        self._stop_camera()
        save_config(self.cfg)
        super().closeEvent(ev)

    def _on_spin(self, val: int) -> None:
        sender = self.sender()
        for key, sp in self.spins.items():
            if sp is sender:
                if key.endswith("_x100"):
                    self.cfg[key[:-5]] = val / 100.0
                else:
                    self.cfg[key] = val
                save_config(self.cfg)
                b = self._backend
                if b is not None:
                    if key == "ear_thr_x100":
                        b.ear_thr = val / 100.0
                    elif key == "dir_thr_x100":
                        b.dir_thr = val / 100.0
                return

    # -- запуск/останов способа ----------------------------------------------
    def _on_combo(self, _i: int) -> None:
        self._start_method()

    def _start_method(self) -> None:
        self._stop_camera()
        cls = self.combo.currentData()
        if cls is None:
            return
        ok, note = self._avail[cls]["ok"], self._avail[cls]["note"]
        if not ok:
            QMessageBox.warning(self, "Способ недоступен", note)
            return
        self._method_cls = cls
        self._dwell_key = None
        self._ema = None
        scr = self.screen().geometry()
        W, H = scr.width(), scr.height()
        if cls.kind == "external":
            html = LAB_DIR / "webgazer_keyboard.html"
            try:
                import os as _os
                _os.startfile(str(html))  # noqa: S606 — только Windows, задумано
            except OSError:
                QMessageBox.warning(self, "Браузер", f"Откройте вручную:\n{html}")
            self.status.setText("WebGazer: страница открыта в браузере (там своя клавиатура)")
            return
        if cls is M.MpRidgeMethod:
            backend = cls(W, H, calib_path=CALIB_PATH)
        elif cls is M.DirectionMethod:
            backend = cls(W, H, dir_thr=self.cfg["dir_thr"])
        elif cls is M.BlinkMethod:
            backend = cls(W, H, ear_thr=self.cfg["ear_thr"])
        else:
            backend = cls(W, H)
        self._backend = backend
        self.overlay.scan_rect = self.overlay.nav_rect = None
        self.overlay.calib_point = self.overlay.gaze = None
        self.overlay.hint = None
        self._scan_stage = "row"
        self._scan_pause_until = 0.0
        self._scan_last_t = time.time()
        self._calibrating = False
        self._thread = CameraThread(backend, self.cam_index)
        self._thread.payload.connect(self._on_payload)
        self._thread.status.connect(self._on_cam_status)
        self._thread.start()
        if cls is M.MpRidgeMethod and getattr(backend, "W", None) is None:
            self._calibrating = True
            self._cal_idx = 0
            backend.begin_collect(*CAL_PTS[0])

    def _stop_camera(self) -> None:
        if self._thread is not None:
            self._thread.stop()
            self._thread = None
        if self._backend is not None:
            self._backend = None
        self.overlay.scan_rect = self.overlay.nav_rect = None
        self.overlay.calib_point = None
        self.overlay.gaze = None
        self.overlay.hint = None
        self._calibrating = False

    def _recalibrate(self) -> None:
        cls = self._method_cls
        if cls is None:
            return
        if cls is M.MpRidgeMethod:
            b = self._backend
            if b is None:
                self._start_method()
                b = self._backend
            b.reset_calibration()
            self._calibrating = True
            self._cal_idx = 0
            b.begin_collect(*CAL_PTS[0])
        elif cls is M.EyeGesturesMethod and self._backend is not None:
            self._backend._restart = True
            self.status.setText("EyeGestures: калибровка начнётся заново")
        elif cls is M.DirectionMethod:
            self._start_method()  # перезапуск = новая нейтраль

    def _on_cam_status(self, msg: str) -> None:
        if msg == "camfail":
            QMessageBox.warning(self, "Камера",
                                "Рабочая вебка не найдена (чёрные/отсутствуют кадры). "
                                "Подключите LifeCam и запустите снова.")

    # -- поток событий от способа --------------------------------------------
    def _on_payload(self, ev: dict) -> None:
        now = time.time()
        dt_ms = (now - self._last_t) * 1000.0
        self._last_t = now
        if ev.get("type") == "error":
            self.status.setText(f"ошибка способа: {ev.get('msg', '')}")
            return
        cls = self._method_cls
        if cls is None:
            return
        extra = []
        if ev.get("fps") is not None:
            extra.append(f"{ev['fps']} fps")
        if ev.get("ear") is not None:
            extra.append(f"EAR {ev['ear']:.2f}")

        if ev.get("type") == "gaze":
            if ev.get("calibrating"):
                self.overlay.gaze = None
                self._dwell_reset()
                cx, cy = ev.get("calib_x"), ev.get("calib_y")
                self.overlay.calib_point = (cx, cy) if cx is not None else None
                self.overlay.hint = (f"EyeGestures: калибровка — следуйте за точкой "
                                     f"{int(ev.get('progress', 0) * 100)}%")
            elif ev.get("x") is None:
                self.overlay.gaze = None
                self._dwell_reset()
            else:
                self.overlay.calib_point = None
                self.overlay.hint = None
                x, y = float(ev["x"]), float(ev["y"])
                a = 0.45
                self._ema = (x, y) if self._ema is None else (
                    self._ema[0] + a * (x - self._ema[0]),
                    self._ema[1] + a * (y - self._ema[1]))
                self.overlay.gaze = self._ema
                self._dwell_update(self._ema[0], self._ema[1], dt_ms)

        elif ev.get("type") == "collect":
            nx, ny = CAL_PTS[self._cal_idx]
            self.overlay.gaze = None
            self.overlay.calib_point = (nx * self.width(), ny * self.height())
            self.overlay.hint = (f"Калибровка 9 точек: точка {self._cal_idx + 1}/9 — "
                                 f"смотрите в точку ({ev.get('got', 0)}/{ev.get('need', 0)})")
            if ev.get("got", 0) >= ev.get("need", 25):
                self._cal_idx += 1
                if self._cal_idx < len(CAL_PTS):
                    self._backend.begin_collect(*CAL_PTS[self._cal_idx])
                else:
                    self._backend.fit_requested = True
                    self.overlay.hint = "Калибровка: обучение модели…"

        elif ev.get("type") == "calib_done":
            self._calibrating = False
            self.overlay.hint = None
            ok = bool(ev.get("ok"))
            self.status.setText("Калибровка завершена" if ok
                                else "Калибровка не удалась (мало сэмплов) — повторите")

        elif ev.get("type") == "dir":
            state = ev.get("state")
            if state == "wait_neutral":
                self.overlay.hint = ("GazeTracking-стиль: смотрите в ЦЕНТР экрана — "
                                     f"собирается нейтраль ({ev.get('collected', 0)}/45)")
            else:
                self.overlay.hint = None
                self._dir_event(state, now)

        elif ev.get("type") == "blink":
            self.overlay.hint = None
            self._blink_event(bool(ev.get("blink")), now)

        base = f"{cls.title.split('(')[0].strip()} | " + " | ".join(extra)
        if self._calibrating:
            base += " | калибровка"
        self.status.setText(base)

    # -- dwell (общий для gaze-способов) --------------------------------------
    def _dwell_reset(self) -> None:
        if self._dwell_key is not None:
            self._dwell_key.progress = 0.0
            self._dwell_key.update()
        self._dwell_key = None
        self._dwell_ms = 0.0

    def _key_at(self, x: float, y: float):
        for k in self.keyboard.all_keys():
            tl = k.mapTo(self, QPoint(0, 0))
            if tl.x() - 4 <= x <= tl.x() + k.width() + 4 and \
               tl.y() - 4 <= y <= tl.y() + k.height() + 4:
                return k
        return None

    def _dwell_update(self, x: float, y: float, dt_ms: float) -> None:
        if self._calibrating:
            return
        k = self._key_at(x, y)
        if k is None:
            self._dwell_reset()
            return
        if k is not self._dwell_key:
            self._dwell_reset()
            self._dwell_key = k
            self._dwell_ms = 0.0
        self._dwell_ms += dt_ms
        need = float(self.cfg["dwell_ms"])
        k.progress = min(0.999, self._dwell_ms / need)
        k.update()
        if self._dwell_ms >= need:
            self._press(k)
            self._dwell_reset()

    def _press(self, k: KeyButton) -> None:
        k.enter_key()
        kid = k.key_id
        tb = self.text_box
        if kid == "space":
            tb.insertPlainText(" ")
        elif kid == "back":
            c = tb.textCursor()
            c.movePosition(c.MoveOperation.Left, c.MoveMode.KeepAnchor)
            c.removeSelectedText()
        elif kid == "clear":
            tb.clear()
        elif kid == "copy":
            QApplication.clipboard().setText(tb.toPlainText())
        elif kid == "upper":
            self._digit_layer = False
            self.keyboard.set_upper(not self.keyboard.upper)
        elif kid == "digits":
            self._digit_layer = not self._digit_layer
            self._apply_layer()
        elif k.kind == "char":
            tb.insertPlainText(k.label)

    def _apply_layer(self) -> None:
        layers = RU_ROWS if not self._digit_layer else DIGIT_ROWS
        for ri, row in enumerate(self.keyboard.rows[:3]):
            for ci, btn in enumerate(row):
                ch = layers[ri % len(layers)][ci % len(layers[ri % len(layers)])]
                btn.base_label = ch
                btn.label = ch.upper() if self.keyboard.upper else ch
                btn.update()

    # -- навигация направлениями (GazeTracking-стиль) --------------------------
    def _dir_event(self, state: str, now: float) -> None:
        if state == "center":
            self._dir_held = None
            if self._nav_center_t == 0.0:
                self._nav_center_t = now
            elif now - self._nav_center_t >= 0.7:
                self._nav_center_t = 0.0
                r, c = self._nav_rc
                row = self.keyboard.rows[r] if r < len(self.keyboard.rows) else []
                if c < len(row):
                    self._press(row[c])
        else:
            self._nav_center_t = 0.0
            if state in ("up", "down", "left", "right"):
                if self._dir_held != state:
                    self._dir_held = state
                    self._dir_last_move = now
                    self._nav_move(state)
        self._nav_show()

    def _nav_move(self, state: str) -> None:
        rows = self.keyboard.rows
        r, c = self._nav_rc
        r = min(r, len(rows) - 1)
        c = min(c, len(rows[r]) - 1)
        if state == "up":
            r = max(0, r - 1)
        elif state == "down":
            r = min(len(rows) - 1, r + 1)
        elif state == "left":
            c = (c - 1) % len(rows[r])
        elif state == "right":
            c = (c + 1) % len(rows[r])
        self._nav_rc = (r, c)

    def _dir_tick(self, now: float) -> None:
        if self._dir_held and now - self._dir_last_move >= 0.35:
            self._dir_last_move = now
            self._nav_move(self._dir_held)
        self._nav_show()

    def _nav_show(self) -> None:
        rows = self.keyboard.rows
        r, c = self._nav_rc
        r = min(r, len(rows) - 1)
        c = min(c, len(rows[r]) - 1)
        k = rows[r][c]
        tl = k.mapTo(self, QPoint(0, 0))
        self.overlay.nav_rect = QRect(tl, k.size())
        self.overlay.update()

    # -- blink-сканирование ----------------------------------------------------
    def _blink_event(self, blink: bool, now: float) -> None:
        if not blink or self._calibrating:
            return
        rows = self.keyboard.rows
        r, c = self._scan_rc
        r = min(r, len(rows) - 1)
        c = min(c, len(rows[r]) - 1)
        if self._scan_stage == "row":
            self._scan_stage = "col"
            self._scan_rc = (r, 0)
            self._scan_pause_until = now + 0.6
        else:
            self._press(rows[r][c])
            self._scan_stage = "row"
            self._scan_rc = (r, 0)
            self._scan_pause_until = now + 0.9
        self._scan_show()

    def _scan_tick(self, now: float) -> None:
        if now < self._scan_pause_until:
            return
        rows = self.keyboard.rows
        if now - self._scan_last_t >= float(self.cfg["scan_ms"]) / 1000.0:
            self._scan_last_t = now
            r, c = self._scan_rc
            r = min(r, len(rows) - 1)
            if self._scan_stage == "row":
                r = (r + 1) % len(rows)
                c = 0
            else:
                c = (c + 1) % len(rows[r])
            self._scan_rc = (r, c)
            self._scan_show()

    def _scan_show(self) -> None:
        rows = self.keyboard.rows
        r, c = self._scan_rc
        r = min(r, len(rows) - 1)
        c = min(c, len(rows[r]) - 1)
        if self._scan_stage == "row":
            last = rows[r][-1]
            tl = rows[r][0].mapTo(self, QPoint(0, 0))
            br = last.mapTo(self, QPoint(last.width(), last.height()))
            rect = QRect(tl, br)
        else:
            k = rows[r][c]
            rect = QRect(k.mapTo(self, QPoint(0, 0)), k.size())
        self.overlay.scan_rect = rect
        self.overlay.update()

    def _on_tick(self) -> None:
        now = time.time()
        for k in self.keyboard.all_keys():
            k.tick(60)
        cls = self._method_cls
        if cls is None or self._thread is None:
            return
        if cls.kind == "blink":
            self._scan_tick(now)
        elif cls.kind == "dir":
            self._dir_tick(now)

    # -- автотест без камеры ----------------------------------------------------
    def run_autotest(self) -> None:
        """Синтетический прогон dwell (без камеры): курсор держится на «а»."""
        key = self.keyboard.by_id.get("а")
        if key is None:
            print("AUTOTEST FAIL: нет клавиши «а»")
            QApplication.instance().exit(1)
            return
        self._method_cls = M.MpRidgeMethod  # только чтобы kind == "gaze"
        self._autotest = True

        def point() -> None:
            tl = key.mapTo(self, QPoint(key.width() // 2, key.height() // 2))
            self._on_payload({"type": "gaze", "x": float(tl.x()), "y": float(tl.y()),
                              "calibrating": False, "progress": 1.0,
                              "face": True, "fps": 0.0})

        self._t_auto = QTimer(self)
        self._t_auto.timeout.connect(point)
        self._t_auto.start(30)
        QTimer.singleShot(7000, self._autotest_check)

    def _autotest_check(self) -> None:
        text = self.text_box.toPlainText()
        ok = "а" in text
        print(f"AUTOTEST {'OK' if ok else 'FAIL'}: text={text!r}")
        QApplication.instance().exit(0 if ok else 1)


# ---------------------------------------------------------------------------
# probe: консольный прогон каждого способа на живой камере (без Qt)
# ---------------------------------------------------------------------------

def _short(ev: dict) -> str:
    parts = []
    for k, v in ev.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.2f}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)[:220]


def _open_camera_console(cam_index):
    candidates = [cam_index] if cam_index is not None else list(range(4))
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        for i in candidates:
            cap = cv2.VideoCapture(int(i), backend)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not cap.isOpened():
                cap.release()
                continue
            good = 0
            for _ in range(10):
                ok, fr = cap.read()
                if ok and fr is not None and float(fr.mean()) > 8.0:
                    good += 1
            if good >= 5:
                print(f"Камера: {i}")
                return cap
            cap.release()
    return None


def probe(cam_index) -> int:
    rows = M.method_availability()
    print("Доступность способов:")
    for r in rows:
        mark = "доступен" if r["ok"] else f"НЕдоступен ({r['note']})"
        print(f"  [{ 'x' if r['ok'] else ' ' }] {r['cls'].id:12s} {mark}")
    cap = _open_camera_console(cam_index)
    if cap is None:
        print("Рабочая камера не найдена")
        return 1
    t0 = time.time()
    summary = []
    for r in rows:
        cls = r["cls"]
        if not r["ok"] or cls.kind == "external":
            continue
        backend = cls(1920, 1080)
        print(f"\n== {cls.id} — {cls.title}")
        try:
            backend.start()
            n_ev = 0
            t_sum = 0.0
            last = None
            for _ in range(60):
                ok, fr = cap.read()
                if not ok:
                    continue
                ts = (time.time() - t0) * 1000.0
                t1 = time.time()
                ev = backend.process_frame(fr, ts)
                t_sum += time.time() - t1
                if ev:
                    n_ev += 1
                    last = ev
            if n_ev:
                print(f"  событий: {n_ev}, среднее {t_sum / n_ev * 1000:.1f} мс/кадр")
                print(f"  последний: {_short(last)}")
            else:
                print("  событий нет (лицо не найдено?)")
        except Exception as e:  # noqa: BLE001
            print(f"  ОШИБКА: {type(e).__name__}: {str(e)[:160]}")
        finally:
            backend.stop()
            summary.append(cls.id)
    cap.release()
    print(f"\nПроверено: {', '.join(summary)}")
    return 0


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Лаборатория gaze-клавиатур: тест чужих открытых способов")
    ap.add_argument("--camera", type=int, default=None,
                    help="индекс камеры (иначе авто-поиск)")
    ap.add_argument("--list", action="store_true", help="показать доступность способов")
    ap.add_argument("--probe", action="store_true",
                    help="консольный прогон способов по живой камере")
    ap.add_argument("--autotest", action="store_true",
                    help="без камеры: синтетический dwell должен нажать «а»")
    args = ap.parse_args()

    if args.list:
        for r in M.method_availability():
            mark = "доступен  " if r["ok"] else f"недоступен ({r['note']})"
            print(f"{r['cls'].id:12s} {mark:44s} {r['cls'].title}")
        return 0
    if args.probe:
        return probe(args.camera)

    if args.autotest:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication(sys.argv)
    app.setApplicationName("gaze-keyboard-lab")
    win = LabWindow(load_config(), cam_index=args.camera)
    win.showFullScreen()
    if args.autotest:
        QTimer.singleShot(500, win.run_autotest)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())