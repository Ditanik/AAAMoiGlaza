#!/usr/bin/env python3
"""«АААМоиГлаза» — десктопное приложение: взгляд + экранная клавиатура.

Реализация ТЗ:
  ФТ-1 — трекинг взгляда с веб-камеры (MediaPipe Face Landmarker)
  Калибровка — 20 точек (5×4); отступление от ФТ-2 /9 согласовано
  ФТ-3 — контрастная экранная клавиатура, dwell-time 0,6–2,0 с
         со шкалой удержания и защитой от ложных нажатий
  ФТ-10 (частично) — кнопка «Пауза»

Запуск:
    python app.py                 # обычный запуск
    python app.py --camera 1      # другая камера
    python app.py --recalibrate   # принудительная перекалибровка
    python app.py --keys          # сразу клавиатура (для отладки)
    python app.py --no-camera     # без камеры (проверка интерфейса)
    python app.py --engine self   # наш движок (MediaPipe + 20 точек)

Движки (config.json → "engine"):
    eyegestures — EyeGestures v4 (GPL-3.0, NativeSensors): калибровка
                  движущейся целью, компенсация позы головы; каждый запуск
                  калибруется заново.
    self        — наш стек: MediaPipe Face Landmarker → признаки глаз и
                  позы → калибровка 20 точек → IDW/ridge-модель.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QPoint, Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from app_config import Config, load_config, save_config
from gaze import EMASmoother, FaceTracker, extract_eye_features
from gaze.calibration import GazeCalibrator
from gaze.dataset import GazeDataset
from gaze.personal import PersonalGazeModel
from keyboard_widget import KeyboardWidget

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
CAL_PATH = ROOT / "calibration.json"
PERSONAL_PATH = ROOT / "personal_model.json"
USAGE_PATH = ROOT / "usage_labels.json"

# Плотная калибровка: 20 точек (5×4), согласованное отступление от ФТ-2 /9.
# Змейка уменьшает перемещение взгляда между соседними целями.
_MARGIN = 0.10
_XS = [0.10, 0.30, 0.50, 0.70, 0.90]
_YS = [0.10, 0.10 + 0.80 / 3, 0.10 + 1.60 / 3, 0.90]
CAL_ORDER = [
    (col, row)
    for row in range(len(_YS))
    for col in (range(len(_XS)) if row % 2 == 0 else reversed(range(len(_XS))))
]

# Ключи, доступные в режиме «Пауза» (ФТ-10)
PAUSE_ALLOWED = {"pause", "recalib"}


# =============================================================================
# Кропы глаз (инкубатор: сырьё для будущей модели по картинке)
# =============================================================================
def _eye_crops(landmarks, frame) -> "np.ndarray | None":
    """Оба глаза 36×60, серые, вокруг центров радужек (468, 473)."""
    try:
        h, w = frame.shape[:2]
        patches = []
        for c in (468, 473):
            p = landmarks[c]
            r = max(12, int(0.045 * w))
            x0, y0 = int(p.x * w) - r, int(p.y * h) - r
            x1, y1 = int(p.x * w) + r, int(p.y * h) + r
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                return None
            g = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            patches.append(cv2.resize(g, (60, 36)))
        return np.stack(patches)        # (2, 36, 60) uint8
    except Exception:  # noqa: BLE001
        return None


# =============================================================================
# Поток камеры (ФТ-1)
# =============================================================================
class GazeWorker(QThread):
    """Читает камеру и отдаёт в GUI признаки взгляда или готовую точку."""

    features_ready = pyqtSignal(float, float, float, float, float,
                                float, float, float, float, float)  # h,v,ear,nh,nv,yaw,pitch,tx,ty,tz
    frame_ready = pyqtSignal(object)                   # аннотированный кадр (np)
    crops_ready = pyqtSignal(object)                   # (2,36,60) uint8, оба глаза серые
    face_lost = pyqtSignal()
    failed = pyqtSignal(str)
    notice = pyqtSignal(str)
    # Движок eyegestures: точка взгляда и внутренняя калибровка движущейся целью
    eg_point = pyqtSignal(float, float)                # точка взгляда в координатах экрана
    eg_calib = pyqtSignal(float, float, int, int)      # цель калибровки, собрано, всего
    eg_ready = pyqtSignal()                            # калибровка завершена

    def __init__(self, cfg: Config, parent=None, size_provider=None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self._stop = False
        self._size_provider = size_provider             # () -> (ширина, высота) окна
        self._eg = None
        self._recab = False

    def stop(self) -> None:
        self._stop = True

    def recalibrate(self) -> None:
        """Запросить перекалибровку (движок eyegestures)."""
        self._recab = True

    def run(self) -> None:
        import cv2

        # DirectShow: MSMF на Windows открывает камеру до ~47 с и после
        # быстрого переоткрытия отдаёт чёрные кадры (наблюдалось 2026-12-03)
        cap = cv2.VideoCapture(self.cfg.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.failed.emit(
                f"Камера #{self.cfg.camera} не открылась.\n"
                "Попробуйте: python app.py --camera 1"
            )
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.face_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.face_height)
        # Фактическое разрешение: многие камеры (особенно VGA) игнорируют запрос
        aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (aw, ah) != (int(self.cfg.face_width), int(self.cfg.face_height)):
            self.notice.emit(
                f"Камера отдаёт {aw}x{ah} вместо {self.cfg.face_width}x{self.cfg.face_height}"
            )

        # Прогрев: сразу после открытия камера может отдавать чёрные кадры —
        # отбрасываем их (иначе в превью и калибровке виден «чёрный экран»)
        warm_ok = False
        for _ in range(45):
            ok, frame = cap.read()
            if not ok:
                self.failed.emit("Камера перестала отдавать кадры.")
                cap.release()
                return
            if float(frame.mean()) > 1.5:
                warm_ok = True
                break
        if not warm_ok:
            self.failed.emit(
                "Камера даёт чёрные кадры: проверьте шторку/объектив и что "
                "камеру не занял другой процесс."
            )
            cap.release()
            return

        # --- Движок EyeGestures: сам детектит лицо и калибруется ---
        if getattr(self.cfg, "engine", "self") == "eyegestures":
            self._run_eyegestures(cap)
            cap.release()
            return

        try:
            tracker = FaceTracker(running_mode="video")
        except FileNotFoundError as e:
            self.failed.emit(str(e))
            cap.release()
            return

        t0 = time.perf_counter()
        while not self._stop:
            ok, frame = cap.read()
            if not ok:
                self.failed.emit("Камера перестала отдавать кадры.")
                break
            if self.cfg.mirror:
                frame = cv2.flip(frame, 1)
            ts_ms = int((time.perf_counter() - t0) * 1000)

            landmarks, pose = tracker.process_full(frame, timestamp_ms=ts_ms)
            if landmarks is None:
                self.face_lost.emit()
                continue

            feats = extract_eye_features(landmarks, frame.shape, pose=pose)
            if feats is None:
                self.face_lost.emit()
                continue

            self.features_ready.emit(
                feats.h_ratio, feats.v_ratio, feats.ear,
                feats.nose_norm[0], feats.nose_norm[1],
                feats.head_yaw, feats.head_pitch,
                feats.head_pos[0], feats.head_pos[1], feats.head_pos[2],
            )

            if getattr(self.cfg, "crops", False):
                cr = _eye_crops(landmarks, frame)
                if cr is not None:
                    self.crops_ready.emit(cr)

            # Лёгкая аннотация для углового превью
            h, w = frame.shape[:2]
            for i in (468, 473):  # центры радужек
                cv2.circle(frame,
                           (int(landmarks[i].x * w), int(landmarks[i].y * h)),
                           6, (0, 140, 255), 2, cv2.LINE_AA)
            for i in (33, 133, 362, 263):  # уголки глаз
                cv2.circle(frame,
                           (int(landmarks[i].x * w), int(landmarks[i].y * h)),
                           2, (0, 220, 120), -1, cv2.LINE_AA)
            scale = 320.0 / w
            preview = cv2.resize(frame, (320, max(1, int(h * scale))))
            self.frame_ready.emit(preview)

        tracker.release()
        cap.release()

    # ------------------------------------------------------------------
    def _run_eyegestures(self, cap) -> None:
        """Цикл с движком EyeGestures v4 (GPL-3.0): точка взгляда + калибровка."""
        import cv2

        from gaze.engine_eyegestures import EyeGesturesEngine, EyeGesturesUnavailable

        try:
            w, h = self._size_provider() if self._size_provider else (1920, 1080)
            self._eg = EyeGesturesEngine(w, h)
        except EyeGesturesUnavailable as e:
            self.failed.emit(str(e))
            return
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"EyeGestures не запустился: {e}")
            return

        prev_cal = True
        while not self._stop:
            ok, frame = cap.read()
            if not ok:
                self.failed.emit("Камера перестала отдавать кадры.")
                break

            if self._recab:
                self._recab = False
                try:
                    self._eg.restart()
                except Exception as e:  # noqa: BLE001
                    self.failed.emit(f"Перезапуск EyeGestures не удался: {e}")
                    break
                prev_cal = True

            out = self._eg.process(frame)
            if out is None:
                self.face_lost.emit()
                continue
            x, y, calibrating, cx, cy = out

            if calibrating:
                self.eg_calib.emit(cx, cy, self._eg.done, self._eg.total)
            else:
                if prev_cal:
                    self.eg_ready.emit()
                self.eg_point.emit(x, y)
            prev_cal = calibrating

            # Превью зеркальное (движку уходит исходный кадр)
            prev = cv2.flip(frame, 1) if self.cfg.mirror else frame
            hh, ww = prev.shape[:2]
            scale = 320.0 / max(ww, 1)
            prev = cv2.resize(prev, (320, max(1, int(hh * scale))))
            self.frame_ready.emit(prev)

        self._eg = None


# =============================================================================
# Оверлей: курсор взгляда + подсказки (рисуется поверх всего)
# =============================================================================
class CursorOverlay(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._pos: tuple[float, float] | None = None
        self._hint: str = ""
        self._paused = False

    def set_cursor(self, pos: tuple[float, float] | None) -> None:
        if pos != self._pos:
            self._pos = pos
            self.update()

    def set_hint(self, text: str) -> None:
        if text != self._hint:
            self._hint = text
            self.update()

    def set_paused(self, paused: bool) -> None:
        if paused != self._paused:
            self._paused = paused
            self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self._pos is not None:
            x, y = self._pos
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 213, 79, 45))
            p.drawEllipse(int(x) - 26, int(y) - 26, 52, 52)
            color = QColor(255, 82, 82) if self._paused else QColor(255, 213, 79)
            p.setPen(QPen(color, 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(int(x) - 14, int(y) - 14, 28, 28)
            p.drawPoint(int(x), int(y))

        if self._hint:
            p.setPen(QColor(255, 90, 90))
            f = QFont("Segoe UI", 20)
            f.setBold(True)
            p.setFont(f)
            p.drawText(self.rect().adjusted(20, 0, -20, -80),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
                       self._hint)

        if self._paused:
            p.setPen(QColor(255, 152, 0))
            f = QFont("Segoe UI", 26)
            f.setBold(True)
            p.setFont(f)
            p.drawText(self.rect().adjusted(0, 16, 0, 0),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                       "ПАУЗА — ввод приостановлен")


# =============================================================================
# Виджет калибровки (ФТ-2)
# =============================================================================
class CalibWidget(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.target: tuple[float, float] | None = None
        self.title = ""
        self.subtitle = ""
        self._phase = 0.0  # фаза пульсации

    def set_target(self, pos: tuple[float, float] | None) -> None:
        if pos != self.target:
            self.target = pos
            self.update()

    def set_text(self, title: str, subtitle: str = "") -> None:
        if (title, subtitle) != (self.title, self.subtitle):
            self.title, self.subtitle = title, subtitle
            self.update()

    def tick(self, dt_ms: int) -> None:
        self._phase = (self._phase + dt_ms / 300.0) % 1.0
        if self.target is not None:
            self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#0b0b10"))

        p.setPen(QColor("#e8e8f0"))
        f = QFont("Segoe UI", 22)
        f.setBold(True)
        p.setFont(f)
        p.drawText(self.rect().adjusted(0, 30, 0, 0),
                   Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                   self.title)
        if self.subtitle:
            p.setPen(QColor("#9a9aa8"))
            p.setFont(QFont("Segoe UI", 14))
            p.drawText(self.rect().adjusted(0, 70, 0, 0),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                       self.subtitle)

        if self.target is not None:
            x, y = self.target
            pulse = int(6 * (0.5 + 0.5 * math.sin(self._phase * 2 * math.pi)))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 82, 82, 60))
            p.drawEllipse(int(x) - 30 - pulse, int(y) - 30 - pulse,
                          60 + 2 * pulse, 60 + 2 * pulse)
            p.setBrush(QColor("#ff5252"))
            p.drawEllipse(int(x) - 16, int(y) - 16, 32, 32)
            p.setBrush(QColor("#ffffff"))
            p.drawEllipse(int(x) - 5, int(y) - 5, 10, 10)


# =============================================================================
# Главное окно
# =============================================================================
class AppWindow(QMainWindow):
    def __init__(self, cfg: Config, force_calib: bool = False,
                 open_keys: bool = False, no_camera: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle("АААМоиГлаза — ввод текста взглядом")

        # --- Состояние ---
        self.smoother = EMASmoother(alpha=cfg.alpha)
        self.calibrator: GazeCalibrator | None = None
        self.engine = getattr(cfg, "engine", "self")     # self | eyegestures
        # Персональная модель (обучается сборщиком / в бою) поверх калибровки
        self.personal: PersonalGazeModel | None = None
        if getattr(cfg, "use_personal", True) and PERSONAL_PATH.exists():
            try:
                self.personal = PersonalGazeModel.load(PERSONAL_PATH)
            except Exception:  # noqa: BLE001
                self.personal = None
        # Dwell-метки для дообучения в бою (с согласия — клавиша «Обучение»)
        self.usage: list[dict] = []
        self._usage_new = 0
        self._usage_fitting = False
        if USAGE_PATH.exists():
            try:
                self.usage = json.loads(USAGE_PATH.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                self.usage = []
        self.eg_pos: tuple[float, float] | None = None   # точка от EyeGestures
        self.eg_calibrated = False                       # его калибровка завершена
        self.eg_progress: tuple[int, int] = (0, 0)       # (собрано, всего)
        self.raw: tuple[float, ...] | None = None       # h, v, ear, nh, nv, yaw, pitch, tx, ty, tz
        self.smooth: tuple[float, ...] | None = None
        self._raw_hist: list[tuple[float, ...]] = []    # сырые кадры для гейта стабильности
        self.state = "calib"            # calib | keys
        self.paused = False
        self.upper = False
        self.text = ""
        self.face_missing_since: float | None = None
        self._status_msg = ""
        self._status_msg_until = 0.0

        # Калибровка: тайминги фаз (мс)
        self.cal_phase = "intro"            # intro | acquire | collect | report
        self.cal_stage = "fit"              # fit — сбор; val — проверка
        self.cal_timer_ms = 0
        self.cal_index = 0
        self.cal_tries = 0
        self._val_cur: list[tuple[float, ...]] = []
        # [(сырые сэмплы, sx, sy)]: нужны для слияния в модель и диагностики
        self._val_buf: list[tuple[list[tuple[float, ...]], float, float]] = []

        # Dwell (ФТ-3)
        self.dwell_key: str | None = None
        self.dwell_t0 = 0.0
        self.cooldown_t0 = 0.0

        # Счётчики
        self._fps_count = 0
        self._fps_last = time.perf_counter()
        self.fps = 0.0
        self._last_tick = time.perf_counter()

        # --- Центральный виджет ---
        central = QWidget()
        self.setCentralWidget(central)
        vbox = QVBoxLayout(central)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)

        # Текстовый дисплей (набранный текст)
        self.text_label = QLabel("")
        self.text_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.text_label.setWordWrap(True)
        self.text_label.setFont(QFont("Segoe UI", 26))
        self.text_label.setStyleSheet(
            "background:#14141b; color:#f5f5fa; padding:14px 20px;"
            "border-bottom:2px solid #2c2c3a;"
        )
        self.text_label.setMinimumHeight(96)
        self.text_label.setMaximumHeight(200)
        vbox.addWidget(self.text_label)

        # Страницы: калибровка / клавиатура
        self.stack = QWidget()
        self.stack_layout = QVBoxLayout(self.stack)
        self.stack_layout.setContentsMargins(0, 0, 0, 0)
        vbox.addWidget(self.stack, 1)

        self.calib_widget = CalibWidget()
        self.keyboard = KeyboardWidget()
        self.stack_layout.addWidget(self.calib_widget)
        self.stack_layout.addWidget(self.keyboard)
        self.keyboard.hide()

        # Строка состояния
        self.status = QLabel("запуск…")
        self.status.setStyleSheet(
            "background:#101016; color:#8f8fa8; padding:6px 14px;"
            "border-top:1px solid #2c2c3a; font-size:14px;"
        )
        self.status.setMinimumHeight(32)
        vbox.addWidget(self.status)

        # Оверлей поверх всего (курсор взгляда)
        self.overlay = CursorOverlay(central)

        # Превью камеры (правый верхний угол)
        self.preview = QLabel(central)
        self.preview.setFixedSize(240, 160)
        self.preview.setStyleSheet(
            "background:#000; border:2px solid #3a3a4a; border-radius:6px;"
        )
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setText("камера")
        self.preview.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        # --- Камера ---
        self.worker: GazeWorker | None = None
        if not no_camera:
            self.worker = GazeWorker(
                cfg, size_provider=lambda: (self.width(), self.height())
            )
            self.worker.features_ready.connect(self.on_features)
            self.worker.frame_ready.connect(self.on_frame)
            self.worker.face_lost.connect(self.on_face_lost)
            self.worker.failed.connect(self.on_worker_failed)
            self.worker.notice.connect(self.flash_status)
            self.worker.eg_point.connect(self.on_eg_point)
            self.worker.eg_calib.connect(self.on_eg_calib)
            self.worker.eg_ready.connect(self.on_eg_ready)
            self.worker.start()

        # --- Выбор страницы ---
        if self.engine == "eyegestures":
            # У EyeGestures калибровка всегда при запуске; модель не сохраняется
            if open_keys or no_camera:
                self.goto_keys()
            else:
                self.goto_calib()
        elif open_keys:
            self.calibrator = GazeCalibrator.load(CAL_PATH)
            self.goto_keys()
        elif not force_calib:
            loaded = GazeCalibrator.load(CAL_PATH)
            # Старый формат (v1, полином без nh/nv) отбрасываем — нужна новая калибровка
            if loaded is not None and loaded.is_trained and loaded.format_version >= 2:
                self.calibrator = loaded
                self.goto_keys()
            else:
                self.goto_calib()
        else:
            self.goto_calib()

        # --- Таймер GUI (~30 Гц) ---
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)

        self.showFullScreen()

    # ------------------------------------------------------------------ UI ---
    def _sync_overlay(self) -> None:
        """Геометрия оверлея и превью = геометрия окна (вызывать после show/resize)."""
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return
        self.overlay.setGeometry(0, 0, w, h)
        self.preview.move(w - self.preview.width() - 14, 14)
        self.overlay.raise_()
        self.preview.raise_()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._sync_overlay()

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        QTimer.singleShot(0, self._sync_overlay)

    def keyPressEvent(self, ev) -> None:
        """ESC — выход из приложения (в fullscreen-окне нет кнопки закрытия)."""
        if ev.key() == Qt.Key.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(ev)

    # ------------------------------------------------------------ Камера ----
    # Гейты стабильности сэмплов (ФТ-2): не пишем сэмплы при моргании и движении
    # головы — зашумлённые точки портят модель (главная причина провала прогона)
    EAR_MIN = 0.16          # ниже — глаз закрыт (моргание)
    HEAD_POS_DELTA = 0.010  # nh+nv за ~6 кадров (норм. коорд. кадра)
    HEAD_ANG_DELTA = 0.05   # yaw+pitch за ~6 кадров (радианы)

    def on_features(self, h: float, v: float, ear: float, nh: float, nv: float,
                    yaw: float = 0.0, pitch: float = 0.0,
                    tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> None:
        self.raw = (h, v, ear, nh, nv, yaw, pitch, tx, ty, tz)
        hist = self._raw_hist
        hist.append(self.raw)
        if len(hist) > 8:
            hist.pop(0)
        self.face_missing_since = None
        self._fps_count += 1

    def _sample_ok(self) -> bool:
        """True — сэмпл можно писать: глаза открыты, голова не движется."""
        r = self.raw
        if r is None:
            return False
        if r[2] < self.EAR_MIN:
            return False
        hist = self._raw_hist
        if len(hist) >= 6:
            old = hist[0]
            dpos = abs(r[3] - old[3]) + abs(r[4] - old[4])
            dang = abs(r[5] - old[5]) + abs(r[6] - old[6])
            if dpos > self.HEAD_POS_DELTA or dang > self.HEAD_ANG_DELTA:
                return False
        return True

    def on_face_lost(self) -> None:
        self.raw = None
        if self.face_missing_since is None:
            self.face_missing_since = time.perf_counter()

    def on_frame(self, frame) -> None:
        try:
            import cv2

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hh, ww, ch = rgb.shape
            qimg = QImage(rgb.data, ww, hh, ch * ww, QImage.Format.Format_RGB888).copy()
            self.preview.setPixmap(
                QPixmap.fromImage(qimg).scaled(
                    self.preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        except Exception:  # noqa: BLE001
            pass

    def on_worker_failed(self, msg: str) -> None:
        self.status.setText(f"ОШИБКА: {msg}")
        QMessageBox.critical(self, "Камера", msg)

    def flash_status(self, msg: str, seconds: float = 2.0) -> None:
        self._status_msg = msg
        self._status_msg_until = time.perf_counter() + seconds

    # ------------------------------------------- EyeGestures (движок v4) ----
    def on_eg_point(self, x: float, y: float) -> None:
        self.eg_pos = (x, y)
        self.face_missing_since = None

    def on_eg_calib(self, x: float, y: float, done: int, total: int) -> None:
        self.eg_progress = (done, total)
        self.face_missing_since = None
        if self.state == "calib":
            self.calib_widget.set_target((x, y))
            self.calib_widget.set_text(
                "Калибровка взгляда — движущаяся цель",
                "Следуйте глазами за точкой, голову держите неподвижно. "
                f"Собрано {done} из {total}." if total else
                "Следуйте глазами за точкой, голову держите неподвижно.",
            )

    def on_eg_ready(self) -> None:
        self.eg_calibrated = True
        self.eg_pos = None
        self.calib_widget.set_target(None)
        self.calib_widget.set_text("Калибровка завершена ✓",
                                   "Переход к клавиатуре…")
        self.flash_status("Калибровка EyeGestures завершена ✓", 3.0)
        self.goto_keys()

    # -------------------------------------------------------- Калибровка ----
    def goto_calib(self) -> None:
        self.state = "calib"
        self.paused = False
        self.overlay.set_paused(False)
        self.calib_widget.show()
        self.keyboard.hide()

        if self.engine == "eyegestures":
            self.eg_calibrated = False
            self.eg_pos = None
            self.eg_progress = (0, 0)
            self.calib_widget.set_target(None)
            self.calib_widget.set_text(
                "Калибровка взгляда — движущаяся цель",
                "Смотрите на точку, которая будет двигаться по экрану. "
                "Голову держите неподвижно. Калибровка займёт около минуты.",
            )
            if self.worker is not None:
                self.worker.recalibrate()
            return

        self.calibrator = GazeCalibrator(1920, 1080)  # реальный размер — при fit
        self.smoother.reset()
        self.raw = self.smooth = None
        self.cal_phase = "intro"          # intro | acquire | collect | report
        self.cal_stage = "fit"            # fit — сбор 20 точек; val — проверка
        self.cal_timer_ms = 0
        self.cal_index = 0
        self.cal_tries = 0
        self._val_cur: list[tuple[float, ...]] = []   # сэмплы текущей проверочной точки
        # [(сырые сэмплы, sx, sy)]: сливаются в модель после честной проверки
        self._val_buf: list[tuple[list[tuple[float, ...]], float, float]] = []
        self.calib_widget.set_target(None)
        self.calib_widget.set_text(
            "Калибровка взгляда — 20 точек (5×4)",
            "Смотрите строго в центр точки. ГОЛОВА НЕПОДВИЖНА — двигайте только глаза! "
            "Дрожание головы отслеживается: кадры с движением не учитываются. "
            "Сбор и проверка каждой из 20 точек, затем 4 промежуточные — около 2 минут.",
        )

    def cal_target_px(self, idx: int) -> tuple[float, float]:
        """Цель для этапа сбора (20 точек калибровки)."""
        col, row = CAL_ORDER[idx]
        return _XS[col] * self.width(), _YS[row] * self.height()

    _QUARTERS = ((0.40, 0.50), (0.60, 0.50), (0.40, 0.10 + 0.40 / 3), (0.60, 0.90 - 0.40 / 3))

    @property
    def _val_total(self) -> int:
        return len(CAL_ORDER) + len(self._QUARTERS)  # 20 + 4 = 24 проверочные точки

    def val_target_px(self, idx: int) -> tuple[float, float]:
        """Цель проверки: 20 сеточных + 4 промежуточные (проверка интерполяции)."""
        if idx < len(CAL_ORDER):
            return self.cal_target_px(idx)
        fx, fy = self._QUARTERS[idx - len(CAL_ORDER)]
        return fx * self.width(), fy * self.height()

    def tick_calibration(self, dt_ms: int) -> None:
        self.cal_timer_ms += dt_ms
        self.calib_widget.tick(dt_ms)

        val = self.cal_stage == "val"
        # Тайминги (мс). Обе фазы сбора: 400 успокоение + 400 пропуск — первый
        # сэмпл через 800 мс после появления точки (иначе в медиану попадает
        # взгляд «по пути» — баг v2, ошибки до 330 px). Между сбором и проверкой
        # ОДНОЙ точки — пауза gap со скрытой целью: пользователь заново переводит
        # взгляд, а разрыв сбор↔проверка = ~1.5 с вместо 30–45 с. Это устраняет
        # дрейф постуры между фазами — главный источник ошибок прогона 4.
        settle_ms = 400
        skip_ms = 400
        gap_ms = 500
        collect_ms = 1200 if val else 1600

        if self.cal_phase == "intro":
            if self.cal_timer_ms >= 3000:
                self.cal_phase = "acquire"
                self.cal_timer_ms = 0
                self._begin_point()

        elif self.cal_phase == "gap":
            # цель скрыта — взгляд отрывается от точки
            if self.cal_timer_ms >= gap_ms:
                self.cal_phase = "acquire"
                self.cal_timer_ms = 0
                self._begin_point()

        elif self.cal_phase == "acquire":
            if self.cal_timer_ms >= settle_ms:
                self.cal_phase = "collect"
                self.cal_timer_ms = 0
                self.smoother.reset()
                self._val_cur = []

        elif self.cal_phase == "collect":
            if (self.cal_timer_ms >= skip_ms and self.smooth is not None
                    and self.calibrator is not None):
                # Пишем только стабильные кадры: глаза открыты, голова не едет
                if self._sample_ok():
                    feat = (self.smooth[0], self.smooth[1], self.smooth[3], self.smooth[4],
                            self.smooth[5], self.smooth[6],
                            self.smooth[7], self.smooth[8], self.smooth[9])
                    if val:
                        self._val_cur.append(feat)
                    else:
                        self.calibrator.add_sample(*feat)
            if self.cal_timer_ms >= collect_ms:
                self._end_current_point()

        # (фаза report — модальное окно, ничего не делаем)

    def _end_current_point(self) -> None:
        val = self.cal_stage == "val"
        if val:
            ok = len(self._val_cur) >= 5
            if ok:
                tx, ty = self.val_target_px(self.cal_index)
                # сырые сэмплы — для слияния в модель и диагностики
                self._val_buf.append((list(self._val_cur), tx, ty))
        else:
            ok = self.calibrator.end_point()  # type: ignore[union-attr]

        if ok:
            self.cal_tries = 0
            if not val:
                # Сбор точки окончен → её же проверка после паузы (gap):
                # цель скрыта, взгляд отрывается, затем точка появляется снова.
                self.cal_stage = "val"
                self.cal_phase = "gap"
                self.cal_timer_ms = 0
                self.calib_widget.set_target(None)
                n = self.cal_index + 1
                self.calib_widget.set_text(
                    f"Точка {n} из {len(CAL_ORDER)} — проверка",
                    "Точка скроется на мгновение — смотрите снова, когда появится.",
                )
                return
            self.cal_index += 1
            if self.cal_index >= self._val_total:
                self.finish_calibration()
                return
            self.cal_stage = "fit" if self.cal_index < len(CAL_ORDER) else "val"
            self.cal_phase = "acquire"
            self.cal_timer_ms = 0
            self._begin_point()
        else:
            # мало сэмплов (лицо пропадало) — повторяем текущий шаг
            self.cal_tries += 1
            if self.cal_stage == "fit":
                head = f"Точка {self.cal_index + 1} из {len(CAL_ORDER)} — сбор"
            elif self.cal_index < len(CAL_ORDER):
                head = f"Точка {self.cal_index + 1} из {len(CAL_ORDER)} — проверка"
            else:
                q = self.cal_index - len(CAL_ORDER) + 1
                head = f"Промежуточная {q} из {len(self._QUARTERS)}"
            self.calib_widget.set_text(
                f"{head} — повтор",
                "Лицо пропадало или голова двигалась! Замрите и смотрите в камеру.",
            )
            self.cal_phase = "acquire"
            self.cal_timer_ms = 0
            self._begin_point(keep_text=True)

    def _begin_point(self, keep_text: bool = False) -> None:
        val = self.cal_stage == "val"
        if val:
            idx = min(self.cal_index, self._val_total - 1)
            target = self.val_target_px(idx)
        else:
            idx = min(self.cal_index, len(CAL_ORDER) - 1)
            target = self.cal_target_px(idx)
            if self.calibrator is not None:
                self.calibrator.start_point(*target)
        self.calib_widget.set_target(target)
        if not keep_text:
            if val:
                if idx < len(CAL_ORDER):
                    head = f"Точка {idx + 1} из {len(CAL_ORDER)} — проверка"
                else:
                    head = (
                        f"Промежуточная точка {idx - len(CAL_ORDER) + 1} "
                        f"из {len(self._QUARTERS)}"
                    )
                self.calib_widget.set_text(head, "Смотрите в центр красной точки.")
            else:
                self.calib_widget.set_text(
                    f"Точка {idx + 1} из {len(CAL_ORDER)} — сбор",
                    "Смотрите в центр красной точки.",
                )

    def finish_calibration(self) -> None:
        """Обучение на сборе → честная проверка на свежих сэмплах → слияние
        проверочных якорей в модель → отчёт по 20 точкам (порог 85%)."""
        self.cal_phase = "report"
        self.calib_widget.set_target(None)
        assert self.calibrator is not None
        self.calibrator.set_screen(self.width() or 1920, self.height() or 1080)
        try:
            self.calibrator.fit()
        except ValueError as e:
            QMessageBox.warning(self, "Калибровка", f"Не удалось обучить модель: {e}")
            self.goto_calib()
            return
        # Гейт считается ДО слияния: модель по обучению на сборе предсказывает
        # медианы свежих сэмплов проверки — честная оценка (не по точкам
        # обучения). Порог 85% — по 20 точкам; 4 промежуточные — отдельная
        # диагностика интерполяции.
        def _median(item: tuple[list[tuple[float, ...]], float, float]):
            samples, sx, sy = item
            med = tuple(float(x) for x in np.median(np.asarray(samples), axis=0))
            return med, sx, sy

        raw = self._val_buf
        grid_pairs = [_median(it) for it in raw[: len(CAL_ORDER)]]
        quart_pairs = [_median(it) for it in raw[len(CAL_ORDER):]]
        if not grid_pairs:
            QMessageBox.warning(self, "Калибровка", "Нет данных проверки.")
            self.goto_calib()
            return
        stats = self.calibrator.evaluate_validation(grid_pairs)
        qs = None
        if quart_pairs:
            qs = self.calibrator.evaluate_validation(quart_pairs)
        # Уточнение: сливаем сэмплы проверки в модель — опорные якоря становятся
        # свежее (та же поза, что при использовании сразу после калибровки).
        self.calibrator.merge_val_points(raw)
        self.calibrator.stats = stats
        self.calibrator.save(CAL_PATH)

        text = stats.as_text()
        if qs is not None:
            q_hits = round(qs.loo_hit_rate * len(quart_pairs))
            text += (
                f"\nПромежуточные точки (диагностика интерполяции, до уточнения): "
                f"{q_hits} из {len(quart_pairs)}, средняя ошибка {qs.mean_err_px:.0f} px"
            )
        text += (f"\nПроверено сеточных точек: {len(grid_pairs)}; порог 85%."
                 f"\nМодель уточнена: +{len(raw)} записей проверки (не новых позиций сетки)."
                 "\nДопуск проверки не гарантирует попадание в каждую клавишу.")

        # Отчёт по 20 точкам; это не проверка буквального ФТ-2 /9.
        box = QMessageBox(self)
        box.setWindowTitle("Калибровка завершена")
        pct = 100 * stats.loo_hit_rate
        if pct >= 85:
            icon, verdict = QMessageBox.Icon.Information, "Порог 85% по 20 точкам достигнут ✓"
        else:
            icon, verdict = QMessageBox.Icon.Warning, "Точность ниже 85% — стоит повторить"
        box.setIcon(icon)
        box.setText(f"{verdict}\n\n{text}")
        btn_repeat = box.addButton("Повторить", QMessageBox.ButtonRole.RejectRole)
        btn_ok = box.addButton("Перейти к клавиатуре", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(btn_ok)  # type: ignore[arg-type]
        box.exec()
        if box.clickedButton() is btn_repeat:
            self.goto_calib()
        else:
            self.goto_keys()

    # ------------------------------------------------------------ Клавиатура
    def goto_keys(self) -> None:
        self.state = "keys"
        self.calib_widget.hide()
        self.keyboard.show()
        self.keyboard.set_paused(self.paused)

    def _has_calibration(self) -> bool:
        if self.engine == "eyegestures":
            return self.eg_calibrated
        return self.calibrator is not None and self.calibrator.is_trained

    def on_key(self, key_id: str) -> None:
        """Срабатывание клавиши (dwell-шкала заполнена)."""
        self.keyboard.flash(key_id)

        if key_id.startswith("ch:"):
            ch = key_id[3:]
            if self.upper and ch.isalpha():
                ch = ch.upper()
            self.text += ch
        elif key_id == "space":
            self.text += " "
        elif key_id == "back":
            self.text = self.text[:-1]
        elif key_id == "enter":
            self.text += "\n"
        elif key_id == "reg":
            self.upper = not self.upper
            self.keyboard.set_upper(self.upper)
        elif key_id == "copy":
            QApplication.clipboard().setText(self.text)
            self.flash_status("Скопировано в буфер обмена ✓")
        elif key_id == "clear":
            self.text = ""
        elif key_id == "pause":
            self.paused = not self.paused
            self.keyboard.set_paused(self.paused)
            self.overlay.set_paused(self.paused)
            self.smoother.reset()
            self._reset_dwell()
        elif key_id == "recalib":
            self.goto_calib()
        elif key_id == "learn":
            self.cfg.online_learning = not getattr(self.cfg, "online_learning", False)
            save_config(self.cfg, CONFIG_PATH)
            state = "ВКЛ — нажатия клавиш будут метками" if self.cfg.online_learning \
                else "выкл"
            self.flash_status(f"Дообучение в бою: {state}", 3.5)
        elif key_id == "dwell-":
            self.cfg.dwell_ms = max(600, self.cfg.dwell_ms - 100)
            save_config(self.cfg, CONFIG_PATH)
            self.flash_status(f"Удержание: {self.cfg.dwell_ms / 1000:.1f} с")
        elif key_id == "dwell+":
            self.cfg.dwell_ms = min(2000, self.cfg.dwell_ms + 100)
            save_config(self.cfg, CONFIG_PATH)
            self.flash_status(f"Удержание: {self.cfg.dwell_ms / 1000:.1f} с")

        self.text_label.setText(self.text if self.text else "")

    def _reset_dwell(self) -> None:
        self.dwell_key = None
        self.dwell_t0 = 0.0
        self.keyboard.set_progress(None, 0.0)

    def tick_dwell(self, pos: tuple[float, float], now_ms: float) -> None:
        """Логика удержания взгляда (ФТ-3) + пауза (ФТ-10)."""
        gpos = self.overlay.mapToGlobal(QPoint(int(pos[0]), int(pos[1])))
        key = self.keyboard.key_at(gpos)

        # Пауза: ввод заблокирован, доступны только «Пауза» и «Калибровка»
        if self.paused and key not in PAUSE_ALLOWED:
            self._reset_dwell()
            return

        if now_ms < self.cooldown_t0:
            self._reset_dwell()
            return

        if key is None or key != self.dwell_key:
            # (в том числе ушли с клавиши — шкала сбрасывается)
            self.dwell_key = key
            self.dwell_t0 = now_ms
            self.keyboard.set_progress(None, 0.0)
            return

        frac = (now_ms - self.dwell_t0) / max(self.cfg.dwell_ms, 1)
        if frac >= 1.0:
            self._collect_usage_label(key)
            self.on_key(key)
            self.cooldown_t0 = now_ms + 350      # защита от двойных срабатываний
            self._reset_dwell()
        else:
            self.keyboard.set_progress(key, frac)

    # -------------------------------------------------- Дообучение в бою ----
    def _collect_usage_label(self, btn) -> None:
        """Dwell-активация клавиши = бесплатная метка (PACE, CHI 2016):
        признаки в момент нажатия → центр клавиши. Только с согласия."""
        if not getattr(self.cfg, "online_learning", False) or self.smooth is None:
            return
        try:
            g = btn.mapToGlobal(QPoint(btn.width() // 2, btn.height() // 2))
            wpos = self.mapFromGlobal(g)
            self.usage.append({
                "f": list(self.smooth[:2] + self.smooth[3:]),
                "x": float(wpos.x()), "y": float(wpos.y()),
            })
            if len(self.usage) > 4000:
                self.usage = self.usage[-4000:]
            self._usage_new += 1
            if self._usage_new >= 150:          # refit каждые ~150 меток (PACE)
                self._usage_new = 0
                self.flash_status("Дообучение по вашим нажатиям…", 1.5)
                self._refit_usage()
        except Exception:  # noqa: BLE001
            pass

    def _refit_usage(self) -> None:
        if self._usage_fitting:
            return
        self._usage_fitting = True
        threading.Thread(target=self._refit_worker, daemon=True).start()

    def _refit_worker(self) -> None:
        """Переобучение персональной модели: датасет сборщика + dwell-метки."""
        try:
            parts_x: list[np.ndarray] = []
            parts_y: list[np.ndarray] = []
            ds_paths = sorted((ROOT / "datasets").glob("dataset_*.json"))
            if ds_paths:
                X, Y = GazeDataset.merge(ds_paths).to_arrays()
                if len(X):
                    parts_x.append(X)
                    parts_y.append(Y)
            if self.usage:
                parts_x.append(np.asarray([r["f"] for r in self.usage], dtype=np.float64))
                parts_y.append(np.asarray([[r["x"], r["y"]] for r in self.usage],
                                          dtype=np.float64))
            if not parts_x:
                return
            X = np.vstack(parts_x)
            Y = np.vstack(parts_y)
            m = PersonalGazeModel()
            m.fit(X, Y)
            m.save(PERSONAL_PATH)
            self.personal = m
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._usage_fitting = False

    # ------------------------------------------------------------- Главный --
    def tick(self) -> None:
        now = time.perf_counter()
        dt_ms = int((now - self._last_tick) * 1000)
        self._last_tick = now
        dt_ms = max(1, min(dt_ms, 200))
        now_ms = now * 1000.0

        # FPS раз в секунду
        if now - self._fps_last >= 1.0:
            self.fps = self._fps_count / (now - self._fps_last)
            self._fps_count = 0
            self._fps_last = now

        # Сглаживание
        if self.raw is not None:
            self.smooth = self.smoother.update(*self.raw)
        else:
            self.smooth = None

        # Подсказки (одна строка, приоритет сверху вниз)
        hint = ""
        if self.face_missing_since and now - self.face_missing_since > 0.6:
            hint = "ЛИЦО НЕ НАЙДЕНО — посмотрите в камеру"
        elif self.state == "keys" and not self._has_calibration():
            hint = "НЕТ КАЛИБРОВКИ — взглядите на «Калибровка»"
        elif self.raw is None and self.worker is None:
            hint = "Камера отключена (--no-camera)"
        self.overlay.set_hint(hint)

        # Курсор взгляда (только на экране клавиатуры)
        pos: tuple[float, float] | None = None
        if self.engine == "eyegestures":
            if self.eg_calibrated and self.eg_pos is not None:
                pos = self.eg_pos
        elif self.smooth is not None:
            if self.personal is not None:
                try:
                    pos = self.personal.predict(self.smooth[:2] + self.smooth[3:])
                except Exception:  # noqa: BLE001
                    self.personal = None
            if pos is None and self._has_calibration():
                pos = self.calibrator.predict(  # type: ignore[union-attr]
                    self.smooth[0], self.smooth[1], self.smooth[3], self.smooth[4],
                    self.smooth[5], self.smooth[6],
                    self.smooth[7], self.smooth[8], self.smooth[9],
                )
        self.overlay.set_cursor(pos if self.state == "keys" else None)

        if self.state == "calib":
            if self.engine == "eyegestures":
                self.calib_widget.tick(dt_ms)
            else:
                self.tick_calibration(dt_ms)
        else:
            self.keyboard.tick(dt_ms)
            if pos is not None:
                self.tick_dwell(pos, now_ms)
            else:
                self._reset_dwell()

        # Строкa состояния
        now_c = time.perf_counter()
        if now_c < self._status_msg_until and self._status_msg:
            msg = self._status_msg
        else:
            if self.smooth is not None:
                hv = (f"h={self.smooth[0]:.2f} v={self.smooth[1]:.2f} "
                      f"EAR={self.smooth[2]:.2f} yaw={self.smooth[5]:.2f} "
                      f"pitch={self.smooth[6]:.2f}")
            else:
                hv = "нет лица"
            mode = "ПАУЗА" if self.paused else "ввод"
            if self.personal is not None:
                cal = (f"персональная ✓ ({self.personal.kind}, "
                       f"{self.personal.val_err_px:.0f} px)")
            else:
                cal = "калибровка ✓" if self._has_calibration() else "калибровки НЕТ"
            learn = " | дообучение: вкл" if getattr(self.cfg, "online_learning", False) else ""
            eng = " | EyeGestures v4 (GPL-3.0)" if self.engine == "eyegestures" else ""
            msg = (f"FPS {self.fps:4.1f} | {hv} | {cal} | "
                   f"удерж {self.cfg.dwell_ms / 1000:.1f} с | {mode}{learn}{eng}")
        self.status.setText(msg)

    # ------------------------------------------------------------- Закрытие --
    def closeEvent(self, ev) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(2000)
        try:
            USAGE_PATH.write_text(
                json.dumps(self.usage, ensure_ascii=False), encoding="utf-8"
            )
        except Exception:  # noqa: BLE001
            pass
        save_config(self.cfg, CONFIG_PATH)
        super().closeEvent(ev)


# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="«АААМоиГлаза» — приложение (ФТ-1..3)")
    p.add_argument("--camera", type=int, default=None, help="индекс камеры")
    p.add_argument("--recalibrate", action="store_true", help="принудительная калибровка")
    p.add_argument("--keys", action="store_true", help="сразу клавиатура (отладка)")
    p.add_argument("--no-camera", action="store_true", help="без камеры (отладка интерфейса)")
    p.add_argument("--engine", choices=("self", "eyegestures"), default=None,
                   help="движок слежения: self (наш) или eyegestures (v4, GPL)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(CONFIG_PATH)
    if args.camera is not None:
        cfg.camera = args.camera
    if args.engine is not None:
        cfg.engine = args.engine

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = AppWindow(
        cfg,
        force_calib=args.recalibrate,
        open_keys=args.keys,
        no_camera=args.no_camera,
    )
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
