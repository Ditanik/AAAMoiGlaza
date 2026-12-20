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
"""

from __future__ import annotations

import argparse
import math
import sys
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
from gaze import (BLINK_EAR, CursorStabilizer, EMASmoother, FaceTracker,
                  OneEuroSmoother, extract_eye_features, open_camera)
from gaze.calibration import FORMAT_VERSION, GazeCalibrator
from keyboard_widget import KeyboardWidget

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
CAL_PATH = ROOT / "calibration.json"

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
PAUSE_ALLOWED = {"pause", "recalib", "center"}

# «Прощение» короткого выхода взгляда за границу клавиши. Без него шум у края
# клавиши обнуляет шкалу удержания, и нажатие становится невозможным: курсор
# дребезжит между двумя клавишами, а прогресс каждый раз сбрасывается.
_GRACE_MS = 150

# Разброс носа (nh/nv) по точкам калибровки, после которого считаем, что голова
# ездила: 3% кадра ≈ 22 px при 1280×720. Вертикаль, вытянутая наклоном головы,
# при использовании «плывёт».
_HEAD_MOTION_WARN = 0.03


# =============================================================================
# Поток камеры (ФТ-1)
# =============================================================================
class GazeWorker(QThread):
    """Читает камеру, считает признаки взгляда и отдаёт их в GUI."""

    features_ready = pyqtSignal(float, float, float, float, float)  # h, v, ear, nh, nv
    frame_ready = pyqtSignal(object)                   # аннотированный кадр (np)
    face_lost = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, cfg: Config, parent=None) -> None:
        super().__init__(parent)
        self.cfg = cfg
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        import cv2

        # open_camera подбирает бэкенд: на Windows MSMF у части USB-камер
        # «открывается», но кадры не отдаёт, а DSHOW работает.
        cap = open_camera(self.cfg.camera, self.cfg.face_width, self.cfg.face_height)
        if cap is None:
            self.failed.emit(
                f"Камера #{self.cfg.camera} не открылась или не отдаёт кадры.\n"
                "Попробуйте: python app.py --camera 1; проверьте, не занята ли\n"
                "камера другой программой и разрешён ли к ней доступ в Windows."
            )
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

            landmarks = tracker.process(frame, timestamp_ms=ts_ms)
            if landmarks is None:
                self.face_lost.emit()
                continue

            feats = extract_eye_features(landmarks, frame.shape)
            if feats is None:
                self.face_lost.emit()
                continue

            self.features_ready.emit(feats.h_ratio, feats.v_ratio, feats.ear,
                                     feats.nose_norm[0], feats.nose_norm[1])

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
                 open_keys: bool = False, no_camera: bool = False,
                 debug: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle("АААМоиГлаза — ввод текста взглядом")

        # --- Отладочный лог (--debug): что видит камера и куда ставится курсор ---
        self._debug_f = None
        self._debug_last = 0.0
        self._last_cursor: tuple[float, float] | None = None
        if debug:
            import csv

            self._debug_f = open(ROOT / "debug_log.csv", "w", encoding="utf-8",
                                 newline="")
            self._debug_w = csv.writer(self._debug_f)
            self._debug_w.writerow([
                "t", "state", "calib_version", "screen_w", "screen_h", "points",
                "raw_h", "raw_v", "raw_ear", "raw_nh", "raw_nv",
                "smooth_h", "smooth_v", "pred_x", "pred_y", "drawn_x", "drawn_y",
                "dwell_key", "blink", "fps", "hint",
            ])
            self._debug_f.flush()
            print(f"[debug] лог: {ROOT / 'debug_log.csv'}", flush=True)

        # --- Состояние ---
        self.smoother = EMASmoother(alpha=cfg.alpha)
        # One Euro для координат курсора: на фиксации гасит дрожание, при
        # переводе взгляда не тормозит (в отличие от EMA).
        self.oneeuro = OneEuroSmoother()
        # Медиана по последним ~0.45 с: убирает одиночные выбросы, из-за
        # которых курсор дрожал на пол-буквы, не добавляя «плывучести».
        self.stabilizer = CursorStabilizer(window_s=0.45)
        self.calibrator: GazeCalibrator | None = None
        self.raw: tuple[float, ...] | None = None       # h, v, ear, nh, nv
        self.smooth: tuple[float, ...] | None = None
        self.state = "calib"            # calib | keys
        self.paused = False
        self.upper = False
        self.text = ""
        self.face_missing_since: float | None = None
        self._status_msg = ""
        self._status_msg_until = 0.0
        self._screen_checked = False     # сверяли ли калибровку с размером окна
        self._last_feature_t = 0.0       # когда последний раз пришли признаки
        self._center_check_pending = False

        # Коррекция дрейфа позы (сессия). Это сдвиг ВХОДНЫХ признаков, а не выхода:
# сдвиг выхода (-300 px) обрезал бы нижнюю часть экрана — нижние клавиши
# становились недостижимыми. Сдвиг признаков сохраняет диапазон модели.
        self.feat_offset = (0.0, 0.0)
        self.center_samples: list[tuple[float, ...]] = []
        self._center_auto = False      # True — замер сделан автопроверкой при старте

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
        # Кандидат на смену клавиши для гистерезиса: (key_id | None, время появления)
        self._pending: tuple[str | None, float] | None = None
        # Глаза закрыты — признаки взгляда в этом кадре недостоверны
        self.blink = False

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
            self.worker = GazeWorker(cfg)
            self.worker.features_ready.connect(self.on_features)
            self.worker.frame_ready.connect(self.on_frame)
            self.worker.face_lost.connect(self.on_face_lost)
            self.worker.failed.connect(self.on_worker_failed)
            self.worker.start()

        # --- Выбор страницы ---
        # Калибровки версий <3 (сделанные до исправления геометрии) смещены
        # относительно окна на высоту панели текста, поэтому использовать их
        # нельзя: нужна новая калибровка.
        if open_keys:
            loaded = GazeCalibrator.load(CAL_PATH)
            if (loaded is not None and loaded.is_trained
                    and loaded.format_version >= FORMAT_VERSION):
                self.calibrator = loaded
            self.goto_keys()
        elif not force_calib:
            loaded = GazeCalibrator.load(CAL_PATH)
            if (loaded is not None and loaded.is_trained
                    and loaded.format_version >= FORMAT_VERSION):
                self.calibrator = loaded
                self.goto_keys()
                # Перед набором — секунда «посмотрите в центр»: компенсируем
                # уход позы, накопившийся с момента калибровки.
                self._center_check_pending = True
            else:
                self.goto_calib()
                if loaded is not None:
                    self.flash_status(
                        "Калибровка от старой версии — пройдите заново", 8.0
                    )
        else:
            self.goto_calib()

        # --- Таймер GUI (~30 Гц) ---
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)

        self.showFullScreen()
        # Загрузка готовой калибровки: сразу компенсируем уход позы.
        # Точка появится через ~1 с — в этот момент смотрите в центр экрана.
        if self._center_check_pending:
            QTimer.singleShot(1000, lambda: self.start_center_check(auto=True))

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
    def on_features(self, h: float, v: float, ear: float, nh: float, nv: float) -> None:
        self.raw = (h, v, ear, nh, nv)
        self._last_feature_t = time.perf_counter()
        self.face_missing_since = None
        self._fps_count += 1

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
        # Камера отвалилась: гасим курсор, чтобы он не «застыл» на последней точке
        self.raw = self.smooth = None
        self.oneeuro.reset()
        self.stabilizer.reset()
        self.overlay.set_cursor(None)
        self._reset_dwell()
        self.face_missing_since = time.perf_counter()
        self.status.setText(f"ОШИБКА: {msg}")
        QMessageBox.critical(self, "Камера", msg)

    def flash_status(self, msg: str, seconds: float = 2.0) -> None:
        self._status_msg = msg
        self._status_msg_until = time.perf_counter() + seconds

    # -------------------------------------------------------- Калибровка ----
    def goto_calib(self) -> None:
        self.state = "calib"
        self.paused = False
        self.overlay.set_paused(False)
        self.calib_widget.show()
        self.keyboard.hide()
        # ВАЖНО: цели калибровки заданы в координатах ОКНА, а CalibWidget рисует
        # их в СВОИХ координатах. Пока страница калибровки лежит в layout под
        # панелью текста (96–128 px), точка рисуется на высоту панели НИЖЕ
        # записанной координаты: модель учит «взгляд → Y − offset», и затем
        # курсор висит выше взгляда на эту величину по всему экрану.
        # Поэтому на время калибровки панель текста и превью камеры скрываются:
        # страница начинается в (0,0), и нарисованное совпадает с записанным.
        self.text_label.hide()
        self.preview.hide()
        QTimer.singleShot(0, self._sync_overlay)
        self.calibrator = GazeCalibrator(1920, 1080)  # реальный размер — при fit
        self.feat_offset = (0.0, 0.0)
        self.center_samples = []
        self._center_auto = False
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
            "Сбор и проверка каждой из 20 точек, затем 4 промежуточные — около 1 мин 45 с.",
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

    def _set_cal_target(self, target: tuple[float, float] | None) -> None:
        """Показать цель, заданную в координатах ОКНА.

        Переводятся в координаты страницы калибровки, поэтому точка всегда
        рисуется ровно там, где её координата уходит в модель. Это защита на
        случай, если страница снова окажется смещена (панель текста, отступы
        layout, другое DPI): раньше цели рисовались на высоту панели текста
        ниже записанных, и курсор уезжал вверх на 96–128 px.
        """
        if target is None:
            self.calib_widget.set_target(None)
            return
        local = self.calib_widget.mapFrom(
            self, QPoint(int(round(target[0])), int(round(target[1])))
        )
        self.calib_widget.set_target((float(local.x()), float(local.y())))

    def tick_calibration(self, dt_ms: int) -> None:
        self.cal_timer_ms += dt_ms
        self.calib_widget.tick(dt_ms)

        # Проверка фиксации в центре (коррекция дрейфа позы)
        if self.cal_phase == "center":
            if self.smooth is not None and not self.blink:
                self.center_samples.append(
                    (self.smooth[0], self.smooth[1], self.smooth[3], self.smooth[4]))
            # ждём не меньше 1.2 с, но даём до 8 с, если лицо ещё не в кадре
            if self.cal_timer_ms >= 1200 and (len(self.center_samples) >= 8
                                              or self.cal_timer_ms >= 8000):
                self.finish_center_check()
            return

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
                    and not self.blink and self.calibrator is not None):
                feat = (self.smooth[0], self.smooth[1], self.smooth[3], self.smooth[4])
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
                "Лицо не было видно! Посмотрите в камеру.",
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
        self._set_cal_target(target)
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

    def _head_motion_note(self) -> str:
        """Предупреждение, если во время калибровки ездила голова.

        Вертикаль, «вытянутая» наклоном головы, работает только пока голова
        стоит в том же положении: при использовании она уплывает. Признак
        движения — разброс носа (nh/nv) по точкам калибровки.
        """
        if self.calibrator is None or len(self.calibrator.points) < 2:
            return ""
        feats = np.asarray([p.median_feat() for p in self.calibrator.points],
                           dtype=float)
        span = float(max(feats[:, 3].max() - feats[:, 3].min(),
                         feats[:, 2].max() - feats[:, 2].min()))
        if span <= _HEAD_MOTION_WARN:
            return ""
        return (f"\n\n⚠ Голова во время калибровки смещалась (нос: {100 * span:.0f}% кадра)."
                "\nВертикаль при этом частично «тянется» наклоном головы и при"
                "\nиспользовании уплывает. Лучше перекалиброваться, держа голову"
                "\nнеподвижно и двигая только глазами.")

    def start_center_check(self, auto: bool = False) -> None:
        """Короткая проверка фиксации в центре экрана — измеряет дрейф позы.

        Даже при идеальной калибровке поза за время калибровки немного уезжает.
        У многих людей вертикальный признак почти плоский, поэтому уход позы
        на 1% кадра даёт сдвиг в треть экрана («приходится смотреть выше»).
        Одна секунда фиксации в центре измеряет этот сдвиг и компенсирует его.

        auto=True — запуск при старте: если замер получился заведомо
        неверным (взгляд был не в центр), коррекция не применяется.
        """
        self._center_auto = auto
        if not self._has_calibration():
            self.goto_keys()
            return
        self.state = "calib"
        self.paused = False
        self.overlay.set_paused(False)
        self.calib_widget.show()
        self.keyboard.hide()
        self.text_label.hide()
        self.preview.hide()
        self._sync_overlay()
        self.cal_phase = "center"
        self.cal_timer_ms = 0
        self.center_samples = []
        # только свежие сэмплы этой проверки
        self.smooth = None
        self.smoother.reset()
        self._set_cal_target((self.width() / 2.0, self.height() / 2.0))
        self.calib_widget.set_text(
            "Проверка взгляда",
            "Смотрите в центр экрана 1 секунду, голову не двигайте.",
        )

    def finish_center_check(self) -> None:
        """Считает сдвиг ПРИЗНАКОВ по фиксации в центре экрана.

        Модель предсказывает для центральной точки не центр (уход позы).
        Находим, насколько нужно подвинуть входные признаки h/v, чтобы
        предсказание попало в центр, и применяем этот сдвиг ко всем кадрам.
        Сдвиг входа, в отличие от сдвига выхода, не обрезает край экрана:
        диапазон модели остаётся прежним, поэтому нижние клавиши достижимы.
        """
        self.calib_widget.set_target(None)
        w, h = self.width(), self.height()
        self.feat_offset = (0.0, 0.0)
        p = None
        if (self.calibrator is not None and len(self.center_samples) >= 5
                and w > 0 and h > 0):
            med = np.median(np.asarray(self.center_samples, dtype=float), axis=0)
            h0, v0, nh0, nv0 = (float(x) for x in med)
            p = self.calibrator.predict(h0, v0, nh0, nv0)
            if p is not None:
                eps = 1e-4
                dh = dv = 0.0
                ph1 = self.calibrator.predict(h0 + eps, v0, nh0, nv0)
                ph0 = self.calibrator.predict(h0 - eps, v0, nh0, nv0)
                pv1 = self.calibrator.predict(h0, v0 + eps, nh0, nv0)
                pv0 = self.calibrator.predict(h0, v0 - eps, nh0, nv0)
                if ph1 is not None and ph0 is not None:
                    slope_h = (ph1[0] - ph0[0]) / (2 * eps)
                    if abs(slope_h) > 1.0:
                        dh = (w / 2.0 - p[0]) / slope_h
                if pv1 is not None and pv0 is not None:
                    slope_v = (pv1[1] - pv0[1]) / (2 * eps)
                    if abs(slope_v) > 1.0:
                        dv = (h / 2.0 - p[1]) / slope_v
                # ограничиваем сдвиг: если смотрели не в центр — не улетаем
                dh = float(np.clip(dh, -0.15, 0.15))
                dv = float(np.clip(dv, -0.15, 0.15))
                far = (abs(p[0] - w / 2.0) > 0.25 * w
                       or abs(p[1] - h / 2.0) > 0.25 * h)
                if far:
                    # замер не похож на фиксацию в центре (смотрели в клавиатуру
                    # или мимо точки) — такую коррекцию не применяем
                    print("[дрейф] замер отклонён: взгляд был не в центр",
                          flush=True)
                    self.flash_status(
                        "Замер отклонён — нажмите «Центр» и смотрите в точку "
                        "в центре экрана", 8.0)
                else:
                    self.feat_offset = (dh, dv)
                    print(f"[дрейф] предсказание ({p[0]:.0f},{p[1]:.0f}) -> "
                          f"сдвиг признаков ({dh:+.4f}, {dv:+.4f})", flush=True)
        self.cal_phase = "report"     # проверка завершена, дальше — клавиатура
        # Если модель «застряла» на границе (взгляд далеко вне диапазона
        # калибровки), коррекция по признакам не спасёт — честно предупреждаем.
        if p is not None and abs(p[1] - h / 2.0) > 0.2 * h and abs(self.feat_offset[1]) < 1e-6:
            self.flash_status(
                "Вертикаль вне диапазона калибровки — пройдите калибровку заново", 10.0
            )
        self.goto_keys()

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
        text += self._head_motion_note()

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
            self.start_center_check()

    # ------------------------------------------------------------ Клавиатура
    def goto_keys(self) -> None:
        self.state = "keys"
        self.text_label.show()
        self.preview.show()
        self._sync_overlay()
        self.oneeuro.reset()
        self.stabilizer.reset()
        self.calib_widget.hide()
        self.keyboard.show()
        self.keyboard.set_paused(self.paused)

    def _has_calibration(self) -> bool:
        return self.calibrator is not None and self.calibrator.is_trained

    def on_key(self, key_id: str) -> None:
        """Срабатывание клавиши (dwell-шкала заполнена)."""
        if key_id is None:            # защита: нажатие «в пустоту» невозможно
            return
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
        elif key_id == "center":
            # перемерить дрейф позы, не проходя калибровку заново
            self.start_center_check()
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
        self._pending = None
        self.keyboard.set_progress(None, 0.0)

    def _begin_dwell(self, key: str, now_ms: float) -> None:
        self.dwell_key = key
        self.dwell_t0 = now_ms
        self._pending = None
        self.keyboard.set_progress(None, 0.0)

    def tick_dwell(self, pos: tuple[float, float], now_ms: float,
                   frozen: bool = False) -> None:
        """Логика удержания взгляда (ФТ-3) + пауза (ФТ-10).

        frozen=True — глаза закрыты (моргание): шкала замирает, но НЕ
        сбрасывается, чтобы моргание во время набора не отменяло прогресс.

        Гистерезис: короткий (<_GRACE_MS) уход взгляда с клавиши — в том числе
        в промежуток между клавишами или на панель текста — прогресс не
        обнуляет. Без этого шум у границы клавиши сбрасывал шкалу каждый кадр,
        и нажатие становилось невозможным даже при хорошей калибровке.
        """
        if frozen:
            return

        gpos = self.overlay.mapToGlobal(QPoint(int(pos[0]), int(pos[1])))
        key = self.keyboard.key_at(gpos)

        # Пауза: ввод заблокирован, доступны только «Пауза» и «Калибровка»
        if self.paused and key not in PAUSE_ALLOWED:
            self._reset_dwell()
            return

        if now_ms < self.cooldown_t0:
            self._reset_dwell()
            return

        # Взгляд ни на одной клавише и накапливать нечего
        if key is None and self.dwell_key is None:
            self.keyboard.set_progress(None, 0.0)
            return

        if key != self.dwell_key:
            # Первое попадание на клавишу — начинаем копить сразу
            if self.dwell_key is None:
                self._begin_dwell(key, now_ms)      # key здесь не None
                return
            # Ушли с клавиши (в т.ч. в промежуток = None): ждём _GRACE_MS
            if self._pending is None or self._pending[0] != key:
                self._pending = (key, now_ms)
                return
            if now_ms - self._pending[1] < _GRACE_MS:
                return
            # Выход затянулся — фиксируем смену
            if key is None:
                self._reset_dwell()
            else:
                self._begin_dwell(key, now_ms)
            return

        self._pending = None
        if key is None:                              # на всякий случай
            self._reset_dwell()
            return
        frac = (now_ms - self.dwell_t0) / max(self.cfg.dwell_ms, 1)
        if frac >= 1.0:
            self.on_key(key)
            self.cooldown_t0 = now_ms + 350      # защита от двойных срабатываний
            self._reset_dwell()
        else:
            self.keyboard.set_progress(key, frac)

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

        # Проверка соответствия калибровки размеру экрана — один раз, когда окно уже
        # получило реальный размер. Калибровка, снятая при другом разрешении
        # (например, на 800×800 в тестах), даёт курсор, застрявший в маленькой
        # области экрана, поэтому её нужно переснять.
        if not self._screen_checked and self.calibrator is not None:
            w, h = self.width(), self.height()
            # ждём, пока окно получит настоящий полноэкранный размер
            # (до этого QMainWindow может отдавать 640×480 по умолчанию)
            if w >= 1024 and h >= 700:
                self._screen_checked = True
                cw, ch = self.calibrator.screen_w, self.calibrator.screen_h
                if abs(cw - w) > 2 or abs(ch - h) > 2:
                    self.flash_status(
                        f"Калибровка снята для экрана {cw}×{ch}, а сейчас {w}×{h} — "
                        "пройдите калибровку заново", 10.0
                    )
                    self.goto_calib()
                    return

        # Сторожевой таймер: если камера перестала присылать признаки (зависла,
# отключилась, сменилась), НЕЛЬЗЯ продолжать сглаживать последний кадр —
# иначе курсор замирает в последней точке и выглядит «застрявшим».
        if self.raw is not None and now - self._last_feature_t > 1.0:
            self.raw = None
            if self.face_missing_since is None:
                self.face_missing_since = now

        # Моргание: закрытые глаза дают недостоверные признаки (радужка теряется,
        # веки схлопываются), поэтому такой кадр не пускаем ни в сглаживание,
        # ни в dwell — иначе курсор прыгает, а шкала удержания срывается.
        self.blink = bool(self.raw is not None and self.raw[2] < BLINK_EAR)
        if self.raw is not None and not self.blink:
            self.smooth = self.smoother.update(*self.raw)
        elif self.raw is None:
            self.smooth = None
        # при моргании self.smooth и курсор замораживаются, а не сбрасываются

        # Подсказки (одна строка, приоритет сверху вниз)
        hint = ""
        if self.face_missing_since and now - self.face_missing_since > 0.6:
            hint = "ЛИЦО НЕ НАЙДЕНО — посмотрите в камеру"
        elif self.state == "keys" and not self._has_calibration():
            hint = "НЕТ КАЛИБРОВКИ — взглядите на «Калибровка»"
        elif self.raw is not None and not (0.05 <= self.raw[3] <= 0.95
                                           and 0.05 <= self.raw[4] <= 0.95):
            # нос у края кадра: лицо видно частично, признаки «плывут»,
            # калибровка по такому кадру получается неточной
            hint = "ЛИЦО У КРАЯ КАДРА — поправьте камеру, лицо должно быть в центре"
        elif self.raw is None and self.worker is None:
            hint = "Камера отключена (--no-camera)"
        self.overlay.set_hint(hint)

        # Курсор взгляда (только на экране клавиатуры)
        pos: tuple[float, float] | None = None
        if self.smooth is not None and self._has_calibration():
            dh, dv = self.feat_offset      # коррекция дрейфа — по ВХОДУ
            pos = self.calibrator.predict(  # type: ignore[union-attr]
                self.smooth[0] + dh, self.smooth[1] + dv,
                self.smooth[3], self.smooth[4]
            )
        if pos is not None:
            # One Euro по координатам: убирает дрожание на фиксации
            pos = self.oneeuro.update(pos[0], pos[1], max(dt_ms / 1000.0, 1e-3))
            # медиана по окну времени: выбросы шума не доходят до курсора
            pos = self.stabilizer.update(pos[0], pos[1], max(dt_ms / 1000.0, 1e-3))
        elif self.raw is None:
            self.oneeuro.reset()
            self.stabilizer.reset()
        drawn = pos if self.state == "keys" else None
        self._last_cursor = drawn
        self.overlay.set_cursor(drawn)

        if self.state == "calib":
            self.tick_calibration(dt_ms)
        else:
            self.keyboard.tick(dt_ms)
            if pos is not None:
                self.tick_dwell(pos, now_ms, frozen=self.blink)
            else:
                self._reset_dwell()

        # Строкa состояния
        now_c = time.perf_counter()
        if now_c < self._status_msg_until and self._status_msg:
            msg = self._status_msg
        else:
            if self.smooth is not None:
                hv = (f"h={self.smooth[0]:.2f} v={self.smooth[1]:.2f} "
                      f"EAR={self.smooth[2]:.2f}{' [моргание]' if self.blink else ''}")
            else:
                hv = "нет лица"
            mode = "ПАУЗА" if self.paused else "ввод"
            cal = "калибровка ✓" if self._has_calibration() else "калибровки НЕТ"
            msg = (f"FPS {self.fps:4.1f} | {hv} | {cal} | "
                   f"удерж {self.cfg.dwell_ms / 1000:.1f} с | {mode}")
        self.status.setText(msg)

        # --- Отладочный лог (--debug): раз в 100 мс -------------------------
        if self._debug_f is not None and now - self._debug_last >= 0.1:
            self._debug_last = now
            cal = self.calibrator

            def cell(v):
                return "" if v is None else round(float(v), 4)

            raw = self.raw or (None,) * 5
            sm = self.smooth or (None,) * 5
            pred = pos or (None, None)
            dr = self._last_cursor or (None, None)
            try:
                self._debug_w.writerow([
                    round(now, 3), self.state,
                    None if cal is None else cal.format_version,
                    None if cal is None else cal.screen_w,
                    None if cal is None else cal.screen_h,
                    None if cal is None else len(cal.points),
                    cell(raw[0]), cell(raw[1]), cell(raw[2]), cell(raw[3]), cell(raw[4]),
                    cell(sm[0]), cell(sm[1]),
                    cell(pred[0]), cell(pred[1]),
                    cell(dr[0]), cell(dr[1]),
                    self.dwell_key, int(self.blink), round(self.fps, 1), hint,
                ])
                self._debug_f.flush()
            except Exception:  # noqa: BLE001 — лог не должен ломать приложение
                self._debug_f = None

    # ------------------------------------------------------------- Закрытие --
    def closeEvent(self, ev) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(2000)
        if self._debug_f is not None:
            try:
                self._debug_f.close()
            except OSError:
                pass
            self._debug_f = None
        save_config(self.cfg, CONFIG_PATH)
        super().closeEvent(ev)


# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="«АААМоиГлаза» — приложение (ФТ-1..3)")
    p.add_argument("--camera", type=int, default=None, help="индекс камеры")
    p.add_argument("--recalibrate", action="store_true", help="принудительная калибровка")
    p.add_argument("--keys", action="store_true", help="сразу клавиатура (отладка)")
    p.add_argument("--no-camera", action="store_true", help="без камеры (отладка интерфейса)")
    p.add_argument("--debug", action="store_true",
                   help="писать debug_log.csv: признаки, предсказание, курсор")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(CONFIG_PATH)
    if args.camera is not None:
        cfg.camera = args.camera

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = AppWindow(
        cfg,
        force_calib=args.recalibrate,
        open_keys=args.keys,
        no_camera=args.no_camera,
        debug=args.debug,
    )
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
