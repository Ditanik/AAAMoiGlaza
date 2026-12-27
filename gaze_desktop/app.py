import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import psutil
from PyQt6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSettings, QSize, QStandardPaths, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QMainWindow, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from aaaglaza.gaze.smoothing import OneEuroSmoother

from .benchmark import PHRASES, CameraCheck, MeasurementHistory, RuntimeMetrics, algorithms, synthetic_fixture, typing_metrics
from .calibration import Calibration
from .live import LiveView, WindowsPointer
from .models import ALGORITHMS, ProfileStore, fit
from .research import ResearchPanel
from .styles import stylesheet
from .training import GAMES, AccuracyRun, Exercise
from .typing_ui import TypingView
from .vision import Camera


MIN_CONFIDENCE = .48
ALGORITHM_NAMES = {
    "linear": "Линейная геометрия", "ridge": "Ridge", "rbf": "RBF", "idw": "IDW", "pose": "Поза + стабильность",
}


def label(text, name="", wrap=False):
    widget = QLabel(text, objectName=name)
    widget.setWordWrap(wrap)
    return widget


def button(text, action, *, primary=False):
    widget = QPushButton(text)
    if primary:
        widget.setObjectName("primary")
    widget.clicked.connect(action)
    return widget


def panel():
    frame = QFrame(objectName="card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 17, 18, 17)
    layout.setSpacing(10)
    return frame, layout


def fit_window_rect(desired, available):
    bounds = available.adjusted(8, 34, -8, -8)
    if not bounds.isValid():
        bounds = available
    width = min(desired.width(), bounds.width())
    height = min(desired.height(), bounds.height())
    x = max(bounds.left(), min(desired.x(), bounds.right() - width + 1))
    y = max(bounds.top(), min(desired.y(), bounds.bottom() - height + 1))
    return QRect(x, y, width, height)


class WindowHeading(QLabel):
    def __init__(self, window):
        super().__init__(objectName="hero")
        self.main_window = window
        self.press_origin = None
        self.setCursor(Qt.CursorShape.SizeAllCursor)
        self.setToolTip("Перетащи заголовок, чтобы переместить окно. Двойной щелчок разворачивает окно.")

    def mousePressEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton
                and not (self.main_window.isMaximized() or self.main_window.isFullScreen())):
            handle = self.main_window.windowHandle()
            if handle is None or not handle.startSystemMove():
                self.press_origin = event.globalPosition().toPoint() - self.main_window.pos()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.press_origin is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.main_window.move(event.globalPosition().toPoint() - self.press_origin)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self.press_origin = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.press_origin = None
            self.main_window.toggle_maximized()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class TargetSurface(QWidget):
    canceled = pyqtSignal()
    continued = pyqtSignal()
    pause_requested = pyqtSignal()

    def __init__(self, parent=None, *, extra_dim=False, game=None, clock=time.monotonic):
        super().__init__(parent, flags=Qt.WindowType.Window)
        self.setWindowTitle("АААМоиГлаза")
        self.target = None
        self.message = ""
        self.progress = 0.0
        self.display_progress = 0.0
        self.origin = None
        self.transition_started = 0.0
        self.duration = .34
        self.settling = .27
        self.samples_after = float("inf")
        self.clock = clock
        self.last_paint = self.clock()
        self.extra_dim = extra_dim
        self.game = game
        self.collected = 0
        self.effect_at = None
        self.effect_started = 0.0
        self.camera_line = ""
        self.details = ""
        self.showing_result = False
        self._actions = QWidget(self)
        self._action_layout = QHBoxLayout(self._actions)
        self._action_layout.setContentsMargins(0, 0, 0, 0)
        self._action_titles = ()
        self._actions.hide()
        self.waiting = False
        self.allow_pause = False
        self.stage = ""
        self.paused = False
        self.passive_close = False
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_actions(self, *actions):
        titles = tuple(title for title, _ in actions)
        if titles == self._action_titles:
            return
        self._action_titles = titles
        while self._action_layout.count():
            action = self._action_layout.takeAt(0).widget()
            action.hide()
            action.deleteLater()
        for index, (title, callback) in enumerate(actions):
            self._action_layout.addWidget(button(title, callback, primary=index == 0))
        self.setCursor(Qt.CursorShape.ArrowCursor if actions else Qt.CursorShape.BlankCursor)
        self._actions.setVisible(bool(actions))
        self.layout_actions()

    def layout_actions(self):
        width = min(max(self._actions.sizeHint().width() + 16, 300), self.width() - 24)
        self._actions.setGeometry(max(12, (self.width()-width)//2), int(self.height()*.70), width, 54)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.layout_actions()

    def set_target(self, xy, message, progress=0.0, waiting=False, *, collected=None, moving=False):
        now = self.clock()
        if self.game and collected is not None and collected > self.collected and self.target is not None:
            self.effect_at = self.target
            self.effect_started = now
        if collected is not None:
            self.collected = collected
        if xy != self.target:
            self.origin = self.visible_target(now) or xy
            self.transition_started = now
            self.samples_after = now + self.duration + self.settling if xy else float("inf")
            self.display_progress = 0.0
        if moving and xy:
            # The trajectory's offset and lockout are owned by AccuracyRun.
            self.origin = xy
            self.samples_after = 0.0
        self.target, self.message, self.progress, self.waiting = xy, message, progress, waiting
        self.update()

    def visible_target(self, now):
        if self.target is None:
            return None
        elapsed = max(0.0, min(1.0, (now - self.transition_started) / self.duration))
        eased = elapsed * elapsed * (3 - 2*elapsed)
        return tuple(start + (end - start) * eased for start, end in zip(self.origin, self.target))

    def accepts_samples(self, timestamp):
        return self.target is not None and timestamp >= self.samples_after

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.canceled.emit()
        elif self.waiting and event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return) and not event.isAutoRepeat():
            self.continued.emit()
        elif self.allow_pause and event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.pause_requested.emit()

    def mousePressEvent(self, _event):
        if self.waiting:
            self.continued.emit()

    def closeEvent(self, event):
        if self.passive_close:
            event.accept()
        else:
            event.ignore()
            QTimer.singleShot(0, self.canceled.emit)

    def paintEvent(self, _event):
        now = self.clock()
        dt = max(0.0, now - self.last_paint)
        self.last_paint = now
        self.display_progress += (self.progress - self.display_progress) * min(1.0, dt * 11)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#141d21" if self.extra_dim else "#243331"))
        p.setFont(QFont("Segoe UI", 13))
        flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
        message_rect = QRectF(self.width()*.1, self.height()*.44, self.width()*.8, 96)
        if self.game and self.effect_at and (elapsed := now - self.effect_started) < .44:
            self.paint_reward(p, elapsed / .44)
        if visible := self.visible_target(now):
            x, y = visible
            center = QPointF(x*self.width(), y*self.height())
            batch_y = self.height() - 105 if y < .68 else 49
            message_rect = QRectF(self.width()*.15, batch_y, self.width()*.7, 65)
            if self.game:
                self.paint_game_target(p, center, now)
            p.setPen(QPen(QColor("#597f74"), 2))
            p.setBrush(Qt.BrushStyle.NoBrush if self.game else QColor("#324844"))
            p.drawEllipse(center, 20, 20)
            p.setPen(QPen(QColor("#83b7a4"), 4, cap=Qt.PenCapStyle.RoundCap))
            p.drawArc(QRectF(center.x()-27, center.y()-27, 54, 54),
                      90*16, int(-360*16*self.display_progress))
            p.setPen(Qt.PenStyle.NoPen)
            if not self.game:
                p.setBrush(QColor("#c0d8cf"))
                p.drawEllipse(center, 5, 5)
        p.setPen(QColor("#c6d6d1"))
        p.drawText(message_rect, int(flags), self.message)
        if self.details and not self.target:
            p.drawText(QRectF(self.width()*.09, self.height()*.56, self.width()*.82, 88), int(flags), self.details)
        p.setPen(QColor("#a8bcb7"))
        key_hint = "Esc — выйти"
        if self.allow_pause and not self.showing_result:
            key_hint += "   ·   Пробел — продолжить" if self.paused else "   ·   Пробел — передышка"
        p.drawText(16, 29, key_hint)
        if self.stage:
            p.drawText(QRectF(self.width()*.55, 10, self.width()*.42, 30),
                       int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), self.stage)
        if self.camera_line:
            p.drawText(QRectF(16, self.height()-35, self.width()-32, 24),
                       int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter), self.camera_line)

    def paint_game_target(self, p, center, now):
        p.setPen(Qt.PenStyle.NoPen)
        if self.game == "firefly":
            p.setBrush(QColor("#608878"))
            p.drawEllipse(center + QPointF(-7, -3), 7, 3)
            p.drawEllipse(center + QPointF(7, -3), 7, 3)
            p.setBrush(QColor("#b3ad68"))
            p.drawEllipse(center, 7, 9)
            p.setBrush(QColor("#e2d38c"))
            p.drawEllipse(center + QPointF(0, 3), 4, 4)
        else:
            for index in (3, 2, 1):
                xy = self.visible_target(now - .038 * index)
                tail = QPointF(xy[0]*self.width(), xy[1]*self.height())
                p.setBrush(QColor(119, 177, 174, 110 // index))
                p.drawEllipse(tail, 6 - index, 6 - index)
            p.setBrush(QColor("#a3c4c0"))
            p.drawEllipse(center, 8, 8)

    def paint_reward(self, p, fraction):
        x, y = self.effect_at
        origin = QPointF(x*self.width(), y*self.height())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(223, 201, 127, int(145*(1-fraction))))
        for i in range(7):
            angle = i * 2 * math.pi / 7
            radius = 9 + 25 * fraction
            center = origin + QPointF(radius * math.cos(angle), radius * math.sin(angle))
            p.drawEllipse(center, 2, 2)


class MainWindow(QMainWindow):
    def __init__(self, *, camera_enabled=True):
        super().__init__()
        self.setWindowTitle("АААМоиГлаза")
        self.setMinimumSize(640, 470)
        self.settings = QSettings()
        app_data = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
        self.store = ProfileStore(app_data / "profiles")
        self.history = MeasurementHistory(app_data / "measurements.json")
        self.session = uuid4().hex
        self.camera_enabled = camera_enabled
        self.camera = None
        self.camera_retired = False
        self.requested_camera = None
        self.last_frame = -1.0
        self.latest = None
        self.last_status_update = 0.0
        self.profile = None
        self.runtime = RuntimeMetrics()
        self.smoother = OneEuroSmoother()
        self.last_prediction = None
        self.process = psutil.Process()
        self.process.cpu_percent()
        self.performance = {}
        self.last_calibration = {}
        self.last_accuracy = {}
        self.last_camera_check = {}
        self.last_synthetic = {}
        self.synthetic_job = None
        self.camera_check = None
        self.research_candidate = None
        self.practice_model = None
        self.calibration_attempts = 0
        self.keyboard_scope_matches = True
        self.last_exercise = {}
        self.game_fixations = []
        self.last_typing = {}
        self.typing_trial = None
        self.live = None
        self.workers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gaze-fit")
        self.scoring = None
        self.surface = None
        self.run = None
        self.surface_opened = 0.0
        self.surface_blurred = None
        self.calibration_ready_frames = deque(maxlen=6)
        self.calibration_started = False
        self.run_kind = ""
        self.exercise = None
        self.game_profile = None
        self.closing = False
        self.maximized_before_fullscreen = False
        self.screen = QApplication.primaryScreen()
        self.screen.geometryChanged.connect(self.screen_changed)
        QApplication.instance().primaryScreenChanged.connect(self.primary_screen_changed)
        self.pages = QStackedWidget()
        self.typing = TypingView(dictionary_path=app_data / "words.json")
        self.typing.selection_committed.connect(self.record_typing_action)
        self.typing.text_edit.textChanged.connect(self.defer_manual_trial_edit)
        self.typing.set_external_enabled(self.settings.value("external", False, type=bool))
        self.build()
        self.typing.method_changed.connect(self.typing_method_changed)
        self.position_window(restore=True)
        self.update_style()
        self.pick_camera(self.camera_index.currentIndex())
        self.navigate("input" if self.profile and camera_enabled else "setup")
        self.timer = QTimer(self, interval=16)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        for key in ("Esc", "Ctrl+Shift+F12"):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut if key == "Esc"
                                else Qt.ShortcutContext.ApplicationShortcut)
            shortcut.activated.connect(self.stop_action)
        fullscreen_key = QShortcut(QKeySequence("F11"), self)
        fullscreen_key.activated.connect(self.toggle_fullscreen)
        QApplication.instance().applicationStateChanged.connect(self.app_state_changed)

    @property
    def size_px(self):
        geo = self.screen.geometry()
        return geo.width(), geo.height()

    @property
    def camera_key(self):
        return f"{sys.platform}:{self.camera_index.currentIndex()}"

    def build(self):
        root = QWidget()
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        sidebar = QWidget(objectName="navigation")
        sidebar.setFixedWidth(196)
        nav = QVBoxLayout(sidebar)
        nav.setContentsMargins(18, 27, 18, 20)
        nav.setSpacing(8)
        nav.addWidget(label("АААМоиГлаза", "brand"))
        nav.addSpacing(22)
        self.nav_group = QButtonGroup(self, exclusive=True)
        self.nav_buttons = {}
        for code, title in (("input", "Ввод текста"), ("setup", "Камера и настройка"),
                            ("training", "Игры и тренировка"), ("research", "Исследование")):
            control = button(title, lambda checked=False, name=code: self.navigate(name))
            control.setObjectName("navButton")
            control.setCheckable(True)
            self.nav_group.addButton(control)
            self.nav_buttons[code] = control
            nav.addWidget(control)
        nav.addStretch()
        nav.addWidget(label("Esc — пауза", "small"))
        shell.addWidget(sidebar)

        content = QWidget(objectName="content")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(25, 22, 25, 22)
        layout.setSpacing(14)
        window_actions = QHBoxLayout()
        window_actions.addStretch()
        self.maximize_control = button("Развернуть", self.toggle_maximized)
        self.fullscreen_control = button("На весь экран", self.toggle_fullscreen)
        self.fullscreen_control.setToolTip("Полноэкранный режим · F11")
        for control in (self.maximize_control, self.fullscreen_control):
            control.setObjectName("windowControl")
            window_actions.addWidget(control)
        layout.addLayout(window_actions)
        heading = QHBoxLayout()
        self.title = WindowHeading(self)
        self.title.setWordWrap(True)
        self.badge = label("Камера выключена", "status")
        heading.addWidget(self.title, 1)
        heading.addWidget(self.badge)
        layout.addLayout(heading)
        self.hint = label("", "description", True)
        layout.addWidget(self.hint)
        self.page_widgets = {"input": self.typing, "setup": self.setup_page(),
                             "training": self.training_page(), "research": self.research_page()}
        self.page_scrolls = {}
        for code, widget in self.page_widgets.items():
            scroll = QScrollArea()
            scroll.setObjectName("pageScroll")
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidget(widget)
            self.page_scrolls[code] = scroll
            self.pages.addWidget(scroll)
        self.pages.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.pages, 1)
        shell.addWidget(content, 1)
        self.setCentralWidget(root)

    def position_window(self, *, restore=False):
        screen = self.windowHandle().screen() if self.windowHandle() else self.screen
        available = screen.availableGeometry()
        remembered = self.settings.value("windowRect", QRect(), type=QRect) if restore else self.geometry()
        if not remembered.isValid() or not remembered.intersects(available):
            remembered = QRect(QPoint(), QSize(1200, 770))
            remembered.moveCenter(available.center())
        self.setGeometry(fit_window_rect(remembered, available))

    def toggle_maximized(self):
        self.typing.reset_gaze()
        if self.isFullScreen() or self.isMaximized():
            self.showNormal()
            self.position_window()
        else:
            self.showMaximized()

    def toggle_fullscreen(self):
        self.typing.reset_gaze()
        if self.isFullScreen():
            if self.maximized_before_fullscreen:
                self.showMaximized()
            else:
                self.showNormal()
                self.position_window()
        else:
            self.maximized_before_fullscreen = self.isMaximized()
            self.showFullScreen()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, "maximize_control"):
            self.maximize_control.setText("В окно" if self.isMaximized() or self.isFullScreen() else "Развернуть")
            self.fullscreen_control.setText("Выйти из полного экрана" if self.isFullScreen() else "На весь экран")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not hasattr(self, "setup_panels"):
            return
        compact = event.size().width() < 1020
        if compact == self.setup_compact:
            return
        self.setup_compact = compact
        camera, calibration, options = self.setup_panels
        for widget in self.setup_panels:
            self.setup_grid.removeWidget(widget)
        if compact:
            self.setup_grid.setColumnStretch(0, 1)
            self.setup_grid.setColumnStretch(1, 0)
            self.setup_grid.addWidget(camera, 0, 0)
            self.setup_grid.addWidget(calibration, 1, 0)
            self.setup_grid.addWidget(options, 2, 0)
        else:
            self.setup_grid.setColumnStretch(0, 56)
            self.setup_grid.setColumnStretch(1, 44)
            self.setup_grid.addWidget(camera, 0, 0)
            self.setup_grid.addWidget(calibration, 0, 1)
            self.setup_grid.addWidget(options, 1, 0, 1, 2)

    def setup_page(self):
        page = QWidget()
        layout = QGridLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        camera_card, camera_layout = panel()
        camera_layout.addWidget(label("Подготовь камеру", "sectionTitle"))
        camera_layout.addWidget(label("Сядь перед экраном и включи свет так, чтобы были видны оба глаза.", "description", True))
        self.preview = label("Предпросмотр выключен", "preview", True)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumHeight(190)
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        camera_layout.addWidget(self.preview, 1)
        choose = QHBoxLayout()
        self.camera_index = QComboBox()
        self.camera_index.setAccessibleName("Камера")
        for idx in range(8):
            self.camera_index.addItem(f"Камера {idx + 1}")
        self.camera_index.setCurrentIndex(max(0, min(7, self.settings.value("camera", 0, type=int))))
        self.camera_index.currentIndexChanged.connect(self.pick_camera)
        self.camera_toggle = button("Выключить камеру", self.toggle_camera)
        self.stable_fps = QCheckBox("Высокая частота камеры")
        self.stable_fps.setChecked(self.settings.value("stableCameraFps", sys.platform == "win32", type=bool))
        self.stable_fps.setEnabled(sys.platform == "win32")
        self.stable_fps.toggled.connect(self.update_camera_mode)
        self.stable_fps.setToolTip("Камера попробует поддерживать частоту при слабом свете. Изображение может стать темнее.")
        choose.addWidget(self.camera_index, 1)
        choose.addWidget(self.camera_toggle)
        camera_layout.addLayout(choose)
        camera_layout.addWidget(self.stable_fps)
        if sys.platform == "win32":
            camera_layout.addWidget(button("Настройки драйвера", self.open_driver_settings))
        self.camera_status = label("", "small", True)
        camera_layout.addWidget(self.camera_status)
        camera_layout.addWidget(label(
            "Видео обрабатывается локально и не записывается. MediaPipe предупреждает о передаче Google "
            "метрик работы библиотеки. Включай камеру, если согласен.", "small", True))
        layout.addWidget(camera_card, 0, 0)

        calibration_card, calibrate = panel()
        calibrate.addWidget(label("Подстрой взгляд", "sectionTitle"))
        calibrate.addWidget(label("Выбери метод и пройди калибровку. Затем смотри на новые цели для проверки точности.", "description", True))
        self.calibrate_button = button("Калибровка со Светлячком", lambda: self.start_calibration("firefly"), primary=True)
        self.quick_button = button("Быстрая · 9 точек", lambda: self.start_calibration("quick"))
        self.standard_calibration = button("Расширенная · 12 точек и поза", lambda: self.start_calibration("full"))
        self.drift_button = button("Уточнить центр", lambda: self.start_calibration("drift"))
        self.calibration_result = label("", "small", True)
        self.setup_algorithm = QComboBox()
        self.setup_algorithm.setAccessibleName("Метод взгляда")
        for identifier in ALGORITHMS:
            self.setup_algorithm.addItem(ALGORITHM_NAMES[identifier], identifier)
        self.setup_algorithm.currentIndexChanged.connect(lambda _: self.select_algorithm(self.setup_algorithm.currentData()))
        calibrate.addWidget(self.setup_algorithm)
        calibrate.addWidget(self.calibrate_button)
        calibrate.addWidget(self.quick_button)
        calibrate.addWidget(self.standard_calibration)
        self.live_button = button("Показать точку взгляда", self.start_live)
        calibrate.addWidget(self.live_button)
        calibrate.addWidget(button("Открыть игры", lambda: self.navigate("training")))
        calibrate.addWidget(self.drift_button)
        calibrate.addWidget(self.calibration_result)
        calibrate.addWidget(button("Открыть диагностику", lambda: self.navigate("research")))
        layout.addWidget(calibration_card, 0, 1)

        options, option_layout = panel()
        option_layout.addWidget(label("Доступность", "sectionTitle"))
        self.dark = QCheckBox("Тёмная тема")
        self.dark.setChecked(self.settings.value("dark", False, type=bool))
        self.dark.toggled.connect(self.update_style)
        self.large = QCheckBox("Крупный текст")
        self.large.setChecked(self.settings.value("large", False, type=bool))
        self.large.toggled.connect(self.update_style)
        self.external_option = QCheckBox("Разрешить отправку в другое окно")
        self.external_option.setChecked(self.settings.value("external", False, type=bool))
        self.external_option.toggled.connect(self.update_external)
        self.external_option.setEnabled(self.typing.external.backend is not None)
        self.dim_calibration = QCheckBox("Ещё темнее фон калибровки")
        self.dim_calibration.setChecked(self.settings.value("dimCalibration", False, type=bool))
        self.dim_calibration.toggled.connect(lambda checked: self.settings.setValue("dimCalibration", checked))
        self.dwell = QSpinBox()
        self.dwell.setRange(350, 1800)
        self.dwell.setSingleStep(50)
        self.dwell.setSuffix(" мс")
        self.dwell.setValue(self.settings.value("dwell", 650, type=int))
        self.dwell.valueChanged.connect(self.update_dwell)
        delay = QHBoxLayout()
        dwell_label = label("Задержка выбора")
        dwell_label.setBuddy(self.dwell)
        delay.addWidget(dwell_label, 1)
        delay.addWidget(self.dwell)
        option_layout.addWidget(self.dark)
        option_layout.addWidget(self.large)
        option_layout.addWidget(self.external_option)
        option_layout.addWidget(self.dim_calibration)
        option_layout.addLayout(delay)
        self.pointer_button = button("Управление мышью · F8 / Esc", self.start_pointer)
        self.allow_clicks = QCheckBox("Нажимать при фиксации взгляда")
        if sys.platform == "win32":
            option_layout.addWidget(self.allow_clicks)
            option_layout.addWidget(self.pointer_button)
            option_layout.addWidget(label("Только с проверенным профилем. F8 — пуск или пауза, Esc — отключить. Для отмены выбора отведи взгляд.", "small", True))
        layout.addWidget(options, 1, 0, 1, 2)
        layout.setColumnStretch(0, 56)
        layout.setColumnStretch(1, 44)
        self.setup_grid = layout
        self.setup_panels = (camera_card, calibration_card, options)
        self.setup_compact = False
        self.update_dwell(self.dwell.value())
        return page

    def training_page(self):
        page = QWidget()
        layout = QGridLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.mouse_training = QCheckBox("Демонстрация мышью · без отслеживания взгляда")
        layout.addWidget(self.mouse_training, 0, 0, 1, 2)
        for i, (code, (title, description)) in enumerate(GAMES.items()):
            frame, column = panel()
            column.addWidget(label(title, "sectionTitle"))
            column.addWidget(label(description, "description", True), 1)
            if code in ("firefly", "comet"):
                column.addWidget(button("Собрать профиль с камерой",
                    lambda checked=False, mode=code: self.start_calibration(mode), primary=True))
            column.addWidget(button("Играть", lambda checked=False, mode=code: self.start_exercise(mode)))
            layout.addWidget(frame, 1 + i // 2, i % 2)
        accuracy, accuracy_layout = panel()
        accuracy_layout.addWidget(label("Проверка точности", "sectionTitle"))
        accuracy_layout.addWidget(label("Контрольные точки в обычной позе и со смещением головы.", "description", True), 1)
        accuracy_layout.addWidget(button("Начать проверку", self.start_accuracy))
        accuracy_layout.addWidget(button("Движущаяся точка", lambda: self.start_accuracy(moving=True)))
        layout.addWidget(accuracy, 3, 1)
        self.game_result = label("", "small", True)
        layout.addWidget(self.game_result, 4, 0, 1, 2)
        self.learn_game_button = button("Проверить обновление по подтверждённым целям", self.learn_from_games)
        self.learn_game_button.hide()
        layout.addWidget(self.learn_game_button, 5, 0, 1, 2)
        return page

    def research_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.research = ResearchPanel(dwell_ms=self.dwell.value())
        self.research.method_changed.connect(self.typing.set_method)
        self.research.dwell_changed.connect(self.dwell.setValue)
        self.research.try_requested.connect(self.try_research_method)
        self.research.trial_requested.connect(self.start_research_trial)
        self.research.compare_requested.connect(self.start_accuracy)
        self.research.algorithm_changed.connect(self.select_algorithm)
        self.research.calibration_requested.connect(lambda: self.start_calibration("full"))
        self.research.live_point_requested.connect(self.start_live)
        for record in self.history.records["typing"]:
            self.research.record_trial(record)
        self.research.set_accuracy_history(self.history.records["accuracy"])
        layout.addWidget(self.research)
        model, row = panel()
        row.addWidget(label("Персональная модель", "sectionTitle"))
        self.algorithm = QComboBox()
        for identifier in ALGORITHMS:
            self.algorithm.addItem(ALGORITHM_NAMES[identifier], identifier)
        self.algorithm.setCurrentIndex(max(0, self.algorithm.findData(
            self.settings.value("algorithm", "pose", type=str))))
        self.algorithm.currentIndexChanged.connect(self.change_algorithm)
        model_controls = QHBoxLayout()
        model_controls.addWidget(label("Метод взгляда"))
        model_controls.addWidget(self.algorithm, 1)
        self.repair_zone = QComboBox()
        for text, xy in (("Слева вверху", (.22, .25)), ("Справа вверху", (.78, .25)),
                         ("Слева внизу", (.22, .76)), ("Справа внизу", (.78, .76)), ("Центр", (.5, .5))):
            self.repair_zone.addItem(text, xy)
        self.repair_button = button("Дообучить область", lambda: self.start_calibration("repair"))
        self.personalize_button = button("Уточнить модель", lambda: self.start_calibration("personalize"))
        self.gesture_calibration_button = button("Настроить жесты для клавиатуры", self.start_keyboard_calibration)
        self.rollback = button("Вернуть предыдущую модель", self.rollback_profile)
        repair_controls = QGridLayout()
        repair_controls.addWidget(self.repair_zone, 0, 0)
        repair_controls.addWidget(self.repair_button, 0, 1)
        repair_controls.addWidget(self.personalize_button, 1, 0)
        repair_controls.addWidget(self.rollback, 1, 1)
        row.addLayout(model_controls)
        row.addLayout(repair_controls)
        row.addWidget(self.gesture_calibration_button)
        self.model_note = label("", "description", True)
        row.addWidget(self.model_note)
        layout.addWidget(model)

        report, column = panel()
        column.addWidget(label("Измерения", "sectionTitle"))
        self.metrics = label("Ожидание данных камеры", "description", True)
        self.accuracy_summary = label("", "description", True)
        self.typing_summary = label("", "description", True)
        self.camera_check_summary = label("Диагностика камеры и сравнение на примере доступны без профиля.", "description", True)
        self.synthetic_summary = label("", "description", True)
        column.addWidget(self.metrics)
        column.addWidget(self.camera_check_summary)
        column.addWidget(self.synthetic_summary)
        column.addWidget(self.accuracy_summary)
        column.addWidget(self.typing_summary)
        actions = QGridLayout()
        actions.addWidget(button("Диагностика камеры", self.start_camera_check), 0, 0)
        self.synthetic_button = button("Сравнить на примере", self.queue_synthetic_check)
        actions.addWidget(self.synthetic_button, 0, 1)
        self.accuracy_button = button("Проверить взгляд", self.start_accuracy)
        actions.addWidget(self.accuracy_button, 1, 0)
        self.moving_accuracy_button = button("Проверить движущуюся точку", lambda: self.start_accuracy(moving=True))
        actions.addWidget(self.moving_accuracy_button, 1, 1)
        actions.addWidget(button("Сохранить отчёт", self.export_report), 2, 0, 1, 2)
        column.addLayout(actions)
        layout.addWidget(report)
        layout.addStretch()
        return page

    def update_style(self):
        self.settings.setValue("dark", self.dark.isChecked())
        self.settings.setValue("large", self.large.isChecked())
        self.setStyleSheet(stylesheet(self.dark.isChecked(), self.large.isChecked()))

    def update_dwell(self, value):
        self.settings.setValue("dwell", value)
        self.typing.set_options(dwell_ms=value)
        if hasattr(self, "research"):
            self.sync_research()

    def sync_research(self):
        profile = self.practice_model or self.profile
        method = ALGORITHM_NAMES[profile.model.algorithm] if profile else ""
        self.research.set_active(self.typing.method, self.dwell.value(), method)

    def typing_method_changed(self, method):
        if self.typing_trial and self.typing_trial["method"] != method:
            self.cancel_typing_trial()
            self.announce("Замер остановлен после смены метода. Начни новый замер с этим методом.")
        self.sync_research()

    def update_external(self, enabled):
        self.settings.setValue("external", enabled)
        self.typing.set_external_enabled(enabled)

    def update_camera_mode(self, enabled):
        self.settings.setValue("stableCameraFps", enabled)
        self.pick_camera(self.camera_index.currentIndex())

    def open_driver_settings(self):
        if self.camera and self.camera.isRunning():
            self.typing.emergency_stop()
            self.camera.request_driver_settings()
            self.announce("Если есть «Компенсация слабого освещения», отключи её и сравни FPS в диагностике.")
        else:
            self.announce("Сначала включи камеру.")

    def screen_changed(self):
        self.stop_action()
        self.research_candidate = None
        self.game_fixations.clear()
        self.load_profile()

    def primary_screen_changed(self, screen):
        if screen is None:
            self.stop_action()
            return
        try:
            self.screen.geometryChanged.disconnect(self.screen_changed)
        except (RuntimeError, TypeError):
            pass
        self.screen = screen
        self.screen.geometryChanged.connect(self.screen_changed)
        self.screen_changed()

    def load_profile(self):
        self.profile = self.store.load(self.camera_key, self.size_px, self.screen.name())
        if self.profile is None and self.store.path(self.camera_key, self.size_px, self.screen.name()).exists():
            self.calibration_result.setText("Сохранённый профиль повреждён или несовместим. Нужна новая калибровка.")
        elif self.profile and not self.profile.validation:
            self.calibration_result.setText("Старый профиль без отчёта. Для системной мыши пройди новую калибровку.")
        else:
            self.calibration_result.clear()
        if self.profile:
            self.algorithm.blockSignals(True)
            self.algorithm.setCurrentIndex(self.algorithm.findData(self.profile.model.algorithm))
            self.algorithm.blockSignals(False)
        self.update_profile_controls()
        self.smoother.reset()

    def update_profile_controls(self):
        screen_profile = self.profile and not self.profile.keyboard_bounds
        self.drift_button.setEnabled(bool(screen_profile))
        self.pointer_button.setEnabled(bool(screen_profile and self.profile.validation))
        self.live_button.setEnabled(bool(self.profile or self.research_candidate))
        self.setup_algorithm.blockSignals(True)
        self.setup_algorithm.setCurrentIndex(self.algorithm.currentIndex())
        self.setup_algorithm.blockSignals(False)
        self.research.set_gaze_active(self.algorithm.currentData())
        self.research.set_gaze_availability(can_calibrate=True, can_show_live=self.live_button.isEnabled(),
                                            can_check=self.live_button.isEnabled())
        self.repair_button.setEnabled(bool(screen_profile))
        self.personalize_button.setEnabled(bool(screen_profile))
        self.rollback.setEnabled(bool(self.profile and self.profile.rollback))
        self.accuracy_button.setEnabled(bool(self.profile or self.research_candidate))
        self.moving_accuracy_button.setEnabled(bool(self.profile or self.research_candidate))
        self.research.set_availability(bool(self.profile or self.research_candidate),
                                       bool(self.profile or self.research_candidate))
        self.sync_research()
        self.learn_game_button.setVisible(bool(self.game_fixations))
        if self.profile:
            text = f"Активная модель · {ALGORITHM_NAMES[self.profile.model.algorithm]}"
            if self.profile.validation and "median_px" in self.profile.validation:
                text += f" · медиана на проверке {self.profile.validation['median_px']:.0f} px"
            if self.profile.keyboard_bounds:
                text += " · область клавиатуры"
        elif self.research_candidate:
            text = "Можно измерить последнюю пробную модель. Для ввода она не применяется."
        else:
            text = "Модели взгляда пока нет. Можно проверить камеру или сравнить методы на примере."
        self.model_note.setText(text)

    def select_algorithm(self, name):
        index = self.algorithm.findData(name)
        if index >= 0:
            self.algorithm.setCurrentIndex(index)

    def change_algorithm(self, _index):
        self.settings.setValue("algorithm", self.algorithm.currentData())
        self.setup_algorithm.blockSignals(True)
        self.setup_algorithm.setCurrentIndex(self.algorithm.currentIndex())
        self.setup_algorithm.blockSignals(False)
        self.research.set_gaze_active(self.algorithm.currentData())
        self.model_note.setText("Выбранный метод используется для точки, проверки и новой калибровки. " + (
            f"Сохранённый профиль для ввода и мыши · {ALGORITHM_NAMES[self.profile.model.algorithm]}."
            if self.profile else "Сначала пройди калибровку."))

    def toggle_camera(self):
        self.camera_enabled = not self.camera_enabled or bool(self.camera and self.camera.error)
        self.pick_camera(self.camera_index.currentIndex())

    def pick_camera(self, index):
        self.settings.setValue("camera", index)
        self.stop_action()
        self.requested_camera = index if self.camera_enabled else None
        self.latest = None
        self.research_candidate = None
        self.practice_model = None
        self.typing.set_external_enabled(self.external_option.isChecked())
        self.calibration_attempts = 0
        self.camera_check = None
        self.game_fixations.clear()
        self.last_frame = -1.0
        self.runtime = RuntimeMetrics()
        self.load_profile()
        if self.camera and self.camera.isRunning():
            self.camera_retired = True
            self.camera.stop()
        else:
            self.open_requested_camera()
        self.camera_toggle.setText("Выключить камеру" if self.camera_enabled else "Включить камеру")

    def open_requested_camera(self):
        previous = self.camera
        self.camera = None
        if previous:
            previous.deleteLater()
        if self.closing or self.requested_camera is None:
            return
        index, self.requested_camera = self.requested_camera, None
        self.camera = Camera(index, self, stable_fps=self.stable_fps.isChecked())
        self.camera_retired = False
        self.camera.finished.connect(self.camera_finished)
        self.camera.start()

    def camera_finished(self):
        if self.closing:
            return
        if self.requested_camera is not None or not self.camera_enabled:
            self.open_requested_camera()
        else:
            self.typing.emergency_stop()

    def app_state_changed(self, state):
        if state != Qt.ApplicationState.ApplicationActive:
            self.typing.reset_gaze()
            self.smoother.reset()
            if self.exercise and not self.exercise.paused and not self.exercise.complete:
                self.exercise.toggle_pause()

    def navigate(self, page):
        if getattr(self, "current_page", None) == "input" and page != "input":
            self.typing.emergency_stop()
            self.cancel_typing_trial()
            self.practice_model = None
            self.typing.set_external_enabled(self.external_option.isChecked())
        self.current_page = page
        self.nav_buttons[page].setChecked(True)
        self.pages.setCurrentWidget(self.page_scrolls[page])
        titles = {"input": "Ввод текста", "setup": "Камера и калибровка",
                  "training": "Игры и тренировка", "research": "Исследование"}
        hints = {
            "input": "Удерживай взгляд на клавише для выбора. Esc приостанавливает ввод.",
            "setup": "Выбери камеру и пройди калибровку для этого экрана.",
            "training": "Светлячок и Комета собирают профиль с камерой. Обычные игры можно начать мышью.",
            "research": "Сравни модели на контрольных точках и измерь набор фразы.",
        }
        self.title.setText(titles[page])
        self.hint.setText(hints[page])
        if page == "training":
            base = self.profile or self.research_candidate
            if not base or base.keyboard_bounds:
                self.mouse_training.setChecked(True)
            elif not self.profile:
                self.announce("Есть только пробная модель. Сними отметку демонстрации мышью, чтобы проверить её в игре.")
        if page == "input":
            QTimer.singleShot(0, self.check_keyboard_placement)
        elif page == "research":
            self.sync_research()

    def announce(self, message):
        self.hint.setText(message)

    def camera_ready(self):
        if self.latest is None or time.monotonic() - self.latest.timestamp > .35:
            self.announce("Пока нет кадров. Проверь камеру на странице настройки.")
            return False
        return True

    def show_on_screen(self, widget):
        widget.winId()
        widget.windowHandle().setScreen(self.screen)
        widget.setGeometry(self.screen.geometry())
        widget.showFullScreen()
        widget.raise_()
        widget.activateWindow()
        widget.windowHandle().requestActivate()
        widget.setFocus()

    def open_surface(self):
        self.close_live()
        self.typing.emergency_stop()
        self.cancel_typing_trial()
        if isinstance(self.run, Calibration):
            self.run.executor = self.workers
        self.surface = TargetSurface(self, extra_dim=self.dim_calibration.isChecked(), game=getattr(self.run, "game", None))
        self.surface.canceled.connect(self.stop_action)
        self.surface.continued.connect(self.advance_pose)
        self.surface.pause_requested.connect(self.pause_calibration)
        self.surface.allow_pause = isinstance(self.run, Calibration)
        self.surface_opened = time.monotonic()
        self.surface_blurred = None
        self.calibration_started = not isinstance(self.run, Calibration)
        self.calibration_ready_frames.clear()
        if not self.calibration_started:
            self.surface.set_target(None, "Проверка камеры перед калибровкой")
            self.surface.set_actions(("Вернуться", self.stop_action))
        self.show_on_screen(self.surface)

    def return_to_setup(self):
        self.close_surface()
        self.navigate("setup")
        self.page_scrolls["setup"].ensureWidgetVisible(self.camera_toggle)

    def pause_calibration(self):
        if isinstance(self.run, Calibration) and self.calibration_started:
            self.run.toggle_pause(time.monotonic())
            self.advance_run(time.monotonic())

    def start_calibration(self, kind):
        if self.surface or self.exercise:
            return
        try:
            if kind == "drift":
                self.run = Calibration.drift(self.size_px, self.profile)
            elif kind == "repair":
                self.run = Calibration.repair(self.size_px, self.profile, self.repair_zone.currentData())
            elif kind == "personalize":
                self.run = Calibration.personalize(self.size_px, self.profile)
            elif kind == "quick":
                self.run = Calibration.quick(self.size_px, self.algorithm.currentData(), self.profile)
            elif kind in ("firefly", "comet"):
                self.run = Calibration.for_game(self.size_px, self.algorithm.currentData(), kind, self.profile)
            else:
                self.run = Calibration(self.size_px, self.algorithm.currentData(), baseline=self.profile)
        except ValueError as error:
            self.announce(str(error))
            return
        self.run_kind = kind
        self.open_surface()

    def keyboard_area(self):
        keys = [key for key in self.typing.keyboard if key.token.startswith("char:")
                and len(key.token) == 6 and key.token[-1].isalpha() and key.isVisible()]
        if not keys:
            return None
        screen_rect = self.screen.geometry()
        viewport = self.page_scrolls["input"].viewport()
        viewport_rect = QRect(viewport.mapToGlobal(QPoint()), viewport.size()).intersected(screen_rect)
        box = QRect()
        for key in keys:
            rect = QRect(key.mapToGlobal(QPoint()), key.size())
            if not viewport_rect.contains(rect):
                return None
            box = box.united(rect)
        width, height = self.size_px
        bounds = ((box.x() - screen_rect.x()) / width, (box.y() - screen_rect.y()) / height,
                  box.width() / width, box.height() / height)
        key_size = (min(key.width() for key in keys) / width, min(key.height() for key in keys) / height)
        return bounds, key_size

    def check_keyboard_placement(self):
        profile = self.practice_model or self.profile
        if not profile or not profile.keyboard_bounds:
            self.keyboard_scope_matches = True
            return
        area = self.keyboard_area()
        if area is None:
            self.keyboard_scope_matches = False
        else:
            current, _ = area
            expected = profile.keyboard_bounds
            letter_width, letter_height = profile.keyboard_key_size
            self.keyboard_scope_matches = (
                max(abs(current[0] - expected[0]), abs(sum(current[0::2]) - sum(expected[0::2]))) <= .65 * letter_width
                and max(abs(current[1] - expected[1]), abs(sum(current[1::2]) - sum(expected[1::2]))) <= .65 * letter_height
            )
        if not self.keyboard_scope_matches:
            self.typing.reset_gaze()
            self.announce("Клавиатура сместилась. Верни прежний размер и положение окна, чтобы продолжить жесты.")

    def start_keyboard_calibration(self):
        if not self.camera_ready():
            return
        if self.windowHandle().screen() is not self.screen:
            self.announce("Перемести окно на основной экран, где работает взгляд.")
            return
        self.navigate("input")
        self.typing.set_method("gesture")
        QTimer.singleShot(0, self.open_keyboard_calibration)

    def open_keyboard_calibration(self):
        area = self.keyboard_area()
        if area is None:
            self.announce("Разверни окно, чтобы все буквенные клавиши были видны, затем запусти настройку жестов.")
            return
        bounds, key_size = area
        try:
            self.run = Calibration.for_keyboard(self.size_px, self.algorithm.currentData(), bounds,
                                               self.profile, key_size=key_size)
        except ValueError as error:
            self.announce(str(error))
            return
        self.run_kind = "keyboard"
        self.open_surface()

    def finish_calibration(self):
        run = self.run
        self.last_calibration = dict(run.report)
        result = run.message
        if run.status == "passed":
            next_profile = run.to_profile(self.camera_key, self.screen.name())
            if next_profile:
                try:
                    self.store.save(next_profile)
                except (OSError, ValueError):
                    result = "Профиль работает до закрытия приложения. Не удалось сохранить его на диск."
                else:
                    result = ("Жесты настроены для этой области клавиатуры. Нажми «Продолжить»."
                              if self.run_kind == "keyboard" else "Калибровка сохранена. Можно перейти к вводу.")
                self.profile = next_profile
                self.mouse_training.setChecked(False)
                self.select_algorithm(next_profile.model.algorithm)
                self.research_candidate = None
                self.calibration_attempts = 0
        else:
            self.calibration_attempts += 1
            training = tuple(run.training)
            if (run.model is not None and len({point.xy for point in training}) >= 6
                    and run.mode in ("full", "keyboard") and len(run.verification) >= 4):
                self.research_candidate = SimpleNamespace(model=run.model, training=training, revision=run.session,
                    verification=tuple(run.verification), validation={"seconds": run.elapsed_seconds},
                    keyboard_bounds=run.keyboard_bounds, keyboard_key_size=run.keyboard_key_size)
            if self.calibration_attempts >= 2:
                result += " Сделай перерыв. Диагностика камеры доступна в «Исследовании»."
        if run.status == "passed" and self.run_kind == "game_learning":
            self.game_fixations.clear()
        self.update_profile_controls()
        self.calibration_result.setText(result)
        self.announce(result)
        surface = self.surface
        surface.showing_result = True
        surface.stage = "Калибровка завершена" if run.status == "passed" else "Проверка калибровки"
        surface.camera_line = ""
        surface.details = self.calibration_details(run.report)
        surface.set_target(None, result)
        if run.status == "passed":
            surface.set_actions(("Показать точку", self.after_calibration_live), ("К вводу", self.open_calibrated_input),
                                ("Закрыть", self.close_surface))
        elif run.can_retry:
            actions = [("Повторить точки", self.retry_calibration)]
            if self.research_candidate and self.research_candidate.revision == run.session:
                actions.append(("Пробная точка", self.after_calibration_live))
            surface.set_actions(*actions, ("Закрыть", self.close_surface))
        elif self.research_candidate and self.research_candidate.revision == run.session:
            surface.set_actions(("Пробная точка", self.after_calibration_live), ("Закрыть", self.close_surface))
        else:
            surface.set_actions(("Закрыть", self.close_surface))

    @staticmethod
    def calibration_details(report):
        if "p90_px" in report:
            return (f"{report['count']} независимых целей   ·   средняя {report['mean_px']:.0f} px   ·   "
                    f"медиана {report['median_px']:.0f} px   ·   P90 {report['p90_px']:.0f} px\n"
                    f"Попадания {report['hit_rate']:.0%}   ·   дрожание {report['jitter_px']:.0f} px   ·   "
                    f"{report['seconds']:.1f} с")
        capture = report.get("capture", {})
        counts = capture.get("counts", {})
        return f"Пригодные кадры {counts.get('valid', 0)} из {counts.get('delivered', 0)}"

    def after_calibration_live(self):
        candidate = self.research_candidate if self.run.status != "passed" else None
        self.close_surface()
        self.start_live(base=candidate)

    def open_calibrated_input(self):
        self.close_surface()
        self.navigate("input")
        self.typing.set_paused(False)

    def retry_calibration(self):
        if not self.run or not self.run.retry():
            return
        self.surface.showing_result = False
        self.surface.details = ""
        self.surface.set_target(None, "Повторная проверка камеры")
        self.surface.set_actions(("Вернуться", self.stop_action))
        self.calibration_started = False
        self.calibration_ready_frames.clear()
        self.surface_opened = time.monotonic()

    def rollback_profile(self):
        if not self.profile or not (previous := self.profile.reverted()):
            return
        try:
            self.store.save(previous)
        except (OSError, ValueError):
            self.announce("Не удалось сохранить предыдущую модель.")
            return
        self.profile = previous
        self.select_algorithm(previous.model.algorithm)
        self.smoother.reset()
        self.update_profile_controls()
        self.announce("Предыдущая модель восстановлена.")

    def selected_model(self, base=None):
        base = base or self.profile or self.research_candidate
        if base is None or base.model.algorithm == self.algorithm.currentData():
            return base
        try:
            model = fit(base.training, self.algorithm.currentData())
        except (ValueError, ArithmeticError):
            self.announce("Для этого метода нужна новая калибровка.")
            return None
        return SimpleNamespace(model=model, training=base.training, verification=getattr(base, "verification", ()),
            revision=self.profile_revision(base), keyboard_bounds=base.keyboard_bounds,
            keyboard_key_size=base.keyboard_key_size, validation=getattr(base, "validation", None))

    def start_live(self, *, base=None):
        if self.surface or self.exercise or not self.camera_ready():
            return
        self.live_base = base or self.profile or self.research_candidate
        tested = self.selected_model(self.live_base)
        if tested is None:
            self.announce("Сначала собери калибровочные точки.")
            return
        self.close_live()
        self.typing.emergency_stop()
        name = ALGORITHM_NAMES[tested.model.algorithm]
        if tested is not self.profile:
            name += " · пробная"
        self.live = LiveView(self.screen, tested.model, name)
        self.live.closed.connect(self.close_live)
        self.live.switch.connect(self.switch_live)
        self.show_on_screen(self.live)

    def switch_live(self, step):
        self.algorithm.setCurrentIndex((self.algorithm.currentIndex() + step) % self.algorithm.count())
        tested = self.selected_model(self.live_base)
        if tested:
            name = ALGORITHM_NAMES[tested.model.algorithm]
            self.live.replace_model(tested.model, name if tested is self.profile else name + " · пробная")

    def start_pointer(self):
        if (sys.platform != "win32" or self.surface or self.exercise or not self.profile
                or self.profile.keyboard_bounds or not self.profile.validation or not self.camera_ready()):
            return
        self.close_live()
        self.typing.emergency_stop()
        self.live = LiveView(self.screen, self.profile.model, ALGORITHM_NAMES[self.profile.model.algorithm],
                             pointer=WindowsPointer(), dwell=self.dwell.value(), clicks=self.allow_clicks.isChecked())
        self.allow_clicks.setChecked(False)
        self.live.closed.connect(self.close_live)
        self.live.setGeometry(self.screen.geometry())
        self.live.show()

    def close_live(self):
        if self.live:
            view, self.live = self.live, None
            view.hide()
            view.deleteLater()
            self.smoother.reset()
            self.last_prediction = None

    def start_accuracy(self, *, moving=False):
        if self.surface or self.exercise:
            return
        tested_model = self.selected_model()
        if tested_model is None:
            self.announce("Сейчас доступны диагностика камеры и сравнение на примере.")
            return
        if self.camera_ready():
            self.run = AccuracyRun(tested_model, self.size_px, time.monotonic(), moving=moving)
            self.run_kind = "accuracy"
            self.open_surface()

    def try_research_method(self, method, dwell):
        if not self.camera_ready():
            return False
        base = self.profile or self.research_candidate
        if base is None:
            self.announce("Сначала собери калибровочные точки для модели взгляда.")
            return False
        algorithm = self.algorithm.currentData()
        try:
            candidate = base.model if base.model.algorithm == algorithm else fit(base.training, algorithm)
        except (ValueError, ArithmeticError):
            self.announce("Не удалось построить выбранную модель из текущих калибровочных точек.")
            return False
        self.navigate("input")
        self.practice_model = SimpleNamespace(model=candidate, training=base.training,
            revision=self.profile_revision(base), keyboard_bounds=base.keyboard_bounds,
            keyboard_key_size=base.keyboard_key_size)
        self.typing.set_external_enabled(False)
        self.typing.set_method(method)
        self.typing.set_options(dwell_ms=dwell)
        self.typing.set_paused(False)
        self.check_keyboard_placement()
        if self.keyboard_scope_matches:
            self.announce("Пробный набор работает в черновике. Метод можно сменить на панели ввода.")
        return self.keyboard_scope_matches

    def start_research_trial(self, method, phrase, dwell):
        if self.typing.text_edit.toPlainText():
            self.announce("Для сопоставимого замера оставь пустой черновик.")
            return
        if phrase not in PHRASES or not self.try_research_method(method, dwell):
            return
        profile = self.practice_model or self.profile
        layout = (self.typing.language, self.typing.upper, self.typing.symbols)
        dictionary = self.typing.dictionary
        dictionary_revision = 0
        if dictionary.enabled and dictionary.path:
            try:
                dictionary_revision = dictionary.path.stat().st_mtime_ns
            except OSError:
                pass
        cohort = f"{self.profile_revision(profile)}|{self.camera_key}|{self.size_px}|{layout}|{dictionary_revision}"
        self.typing_trial = {
            "reference": phrase.casefold(), "phrase": phrase, "start": time.monotonic(), "source": set(),
            "corrections": 0, "matches": 0, "letter_attempts": 0, "expected_text": "",
            "method": method, "dwell_ms": dwell, "algorithm": profile.model.algorithm,
            "cohort": cohort, "profile_revision": self.profile_revision(profile), "runtime": RuntimeMetrics(),
        }
        self.announce(f"Набери «{phrase}». Клавиша Ввод завершает замер. Esc — выйти.")
        self.finish_trial_shortcut = QShortcut(QKeySequence("Return"), self)
        self.finish_trial_shortcut.activated.connect(self.finish_typing_trial)

    @staticmethod
    def profile_revision(profile):
        if not profile:
            return ""
        if revision := getattr(profile, "revision", ""):
            return revision
        verification = getattr(profile, "verification", ())
        if verification:
            return verification[-1].session
        return profile.training[-1].session if profile.training else ""

    def start_camera_check(self):
        if not self.camera_ready():
            return
        self.camera_check = CameraCheck(time.monotonic())
        self.camera_check_summary.setText("Измеряю шесть секунд. Можно смотреть естественно и моргать.")

    def finish_camera_check(self, now):
        result = self.camera_check.report(now)
        self.camera_check = None
        result["fps_control"] = self.camera.fps_control_status if self.camera else ""
        self.last_camera_check = result
        if not result["frames"]:
            self.camera_check_summary.setText("За шесть секунд камера не отдала кадров.")
            return
        fps = result.get("capture_fps_median", result["delivered_fps"])
        message = f"Камера {fps:.1f} кадр/с · приложение {result['delivered_fps']:.1f} кадр/с · " \
                  f"глаза видны в {result['valid_frames_pct']:.0f}% кадров."
        if fps < 18:
            message += " Частота ограничена на захвате. Проверь режим высокой частоты и свет на лице."
        elif result["valid_frames_pct"] < 65:
            message += " Посмотри, что перекрывает глаза на предпросмотре."
        self.camera_check_summary.setText(message)

    def queue_synthetic_check(self):
        if self.synthetic_job is not None:
            return
        self.synthetic_button.setEnabled(False)
        self.synthetic_size = self.size_px
        self.synthetic_job = self.workers.submit(algorithms, *synthetic_fixture(), self.synthetic_size)
        self.synthetic_summary.setText("Сравниваю методы на одинаковых искусственных данных…")

    def run_synthetic_check(self):
        if self.synthetic_job is not None:
            job, self.synthetic_job = self.synthetic_job, None
            self.synthetic_button.setEnabled(True)
            if self.synthetic_size != self.size_px:
                self.synthetic_summary.setText("Размер экрана изменился. Повтори сравнение.")
                return
            try:
                self.last_synthetic = job.result()
            except (ValueError, ArithmeticError, RuntimeError) as error:
                self.synthetic_summary.setText(f"Не удалось сравнить модели. {error}")
                return
        else:
            self.last_synthetic = algorithms(*synthetic_fixture(), self.size_px)
        self.research.tabs.setCurrentIndex(3)
        self.page_scrolls["research"].verticalScrollBar().setValue(0)
        self.research.record_comparison({"source": "synthetic", "screen_size": self.size_px, "algorithms": self.last_synthetic})
        model_results = " · ".join(f"{ALGORITHM_NAMES[name]} {record['all']['median_px']:.0f} px"
                                   for name, record in self.last_synthetic.items() if "all" in record)
        self.synthetic_summary.setText(f"Медиана на искусственном примере · {model_results}")

    def advance_pose(self):
        if isinstance(self.run, AccuracyRun) and self.run.waiting:
            self.run.advance_pose(time.monotonic())

    def start_exercise(self, mode):
        mouse = self.mouse_training.isChecked()
        if self.surface or self.exercise or (not mouse and not self.camera_ready()):
            return
        self.game_profile = None if mouse else self.selected_model()
        if not mouse and (not self.game_profile or self.game_profile.keyboard_bounds):
            self.announce("Для управления игрой нужна калибровка всего экрана. Можно явно выбрать мышь.")
            return
        self.close_live()
        self.smoother.reset()
        self.typing.emergency_stop()
        self.exercise = Exercise(mode)
        self.exercise.trial = bool(not mouse and self.game_profile is not self.profile)
        self.exercise.use_mouse = mouse
        self.exercise.finished.connect(self.finish_exercise)
        self.exercise.exit_requested.connect(self.close_exercise)
        self.show_on_screen(self.exercise)

    def finish_exercise(self, result):
        self.last_exercise = dict(result)
        if self.game_profile:
            self.last_exercise.update(algorithm=self.game_profile.model.algorithm,
                                      trial=self.game_profile is not self.profile)
        detail = (f"возвратов мяча {result['paddle_returns']}" if result['mode'] == "arkanoid"
                  else f"время с целью {result['inside_seconds']:.1f} с")
        self.game_result.setText(f"{GAMES[result['mode']][0]} · очки {result['score']} · {detail}")

    def close_exercise(self):
        if self.exercise:
            exercise, self.exercise = self.exercise, None
            self.game_profile = None
            exercise.timer.stop()
            points = tuple(exercise.accepted_fixations)
            if points:
                # The game stores only explicitly confirmed, stationary labels.
                self.game_fixations = [*self.game_fixations, *points][-36:]
                self.learn_game_button.setVisible(True)
                self.game_result.setText(f"Подтверждённые цели доступны для обучения: {len(self.game_fixations)}")
            exercise.close()
            exercise.deleteLater()

    def learn_from_games(self):
        if not self.game_fixations:
            return
        try:
            if self.profile:
                run = Calibration.personalize(self.size_px, self.profile, self.game_fixations)
            else:
                run = Calibration.from_training(self.size_px, self.algorithm.currentData(), self.game_fixations)
        except (ValueError, AttributeError) as error:
            self.announce(str(error))
            return
        self.run = run
        self.run_kind = "game_learning"
        self.open_surface()

    def close_surface(self):
        if self.scoring:
            self.scoring.cancel()
            self.scoring = None
        if self.surface:
            surface, self.surface = self.surface, None
            surface.passive_close = True
            surface.close()
            surface.deleteLater()
        self.run = None
        self.run_kind = ""
        self.calibration_started = False
        self.surface_blurred = None
        self.smoother.reset()

    def stop_action(self):
        self.close_live()
        if self.exercise:
            self.close_exercise()
        elif self.surface:
            self.close_surface()
            self.announce("Процедура прервана.")
        self.typing.emergency_stop()
        self.cancel_typing_trial()

    def record_typing_action(self, action, source):
        trial = self.typing_trial
        if trial is None:
            return
        if action == "\n":
            self.finish_typing_trial()
            return
        trial["source"].add(source)
        previous, current = trial["expected_text"], self.typing.text_edit.toPlainText()
        if len(current) < len(previous) or action in ("backspace", "undo", "clear"):
            trial["corrections"] += 1
        if len(current) == len(previous) + 1 and current.startswith(previous) and current[-1].isalpha():
            trial["letter_attempts"] += 1
            trial["matches"] += trial["reference"][len(previous):len(current)] == current[-1].casefold()
        trial["expected_text"] = current

    def defer_manual_trial_edit(self):
        if self.typing_trial:
            QTimer.singleShot(0, self.record_manual_trial_edit)

    def record_manual_trial_edit(self):
        trial = self.typing_trial
        if trial is None:
            return
        current = self.typing.text_edit.toPlainText()
        if current == trial["expected_text"]:
            return
        trial["source"].add("physical_keyboard")
        trial["corrections"] += len(current) < len(trial["expected_text"])
        trial["expected_text"] = current

    def finish_typing_trial(self):
        if not self.typing_trial:
            return
        trial = self.typing_trial
        entered = self.typing.text_edit.toPlainText().strip().casefold()
        if not entered:
            self.announce("Введите хотя бы часть контрольной фразы, чтобы измерить набор.")
            return
        self.last_typing = typing_metrics(trial["reference"], entered,
                                          time.monotonic() - trial["start"], trial["corrections"])
        self.last_typing["letter_action_hit_rate"] = round(trial["matches"] / trial["letter_attempts"], 4) if trial["letter_attempts"] else None
        self.last_typing["letter_attempts"] = trial["letter_attempts"]
        if self.typing.text_edit.toPlainText().strip() != trial["expected_text"].strip():
            trial["source"].add("physical_keyboard")
        self.last_typing["input_sources"] = sorted(trial["source"])
        self.last_typing.update({key: trial[key] for key in ("method", "phrase", "dwell_ms", "algorithm", "cohort", "profile_revision")})
        timing = trial["runtime"].values()
        self.last_typing["camera_fps"] = timing.get("capture_fps_median", timing.get("fps_median"))
        self.last_typing["model_label"] = ALGORITHM_NAMES[trial["algorithm"]]
        self.last_typing["fps_range"] = timing.get("capture_fps_p10")
        self.store_measurement("typing", self.last_typing)
        self.research.record_trial(self.last_typing)
        self.cancel_typing_trial()
        self.typing_summary.setText(f"Набор · {self.last_typing['wpm_5_chars']} слов/мин · ошибок {self.last_typing['cer']:.1%} · исправлений {trial['corrections']}")
        self.announce(self.typing_summary.text())

    def store_measurement(self, kind, report):
        report["session"] = self.session
        report["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            self.history.add(kind, report)
        except (OSError, ValueError):
            self.announce("Измерение рассчитано. Сохранить его локально не удалось.")

    def cancel_typing_trial(self):
        if self.typing_trial:
            self.typing.set_external_enabled(self.external_option.isChecked() and self.practice_model is None)
        self.typing_trial = None
        if shortcut := getattr(self, "finish_trial_shortcut", None):
            shortcut.setEnabled(False)
            shortcut.deleteLater()
            self.finish_trial_shortcut = None

    def export_report(self):
        name, _ = QFileDialog.getSaveFileName(self, "Сохранить измерения", "gaze-report.json", "JSON (*.json)")
        if not name:
            return
        report = {"screen_logical_px": self.size_px, "runtime": self.performance,
                  "calibration": self.last_calibration, "accuracy": self.last_accuracy,
                  "camera_diagnostic": self.last_camera_check, "synthetic": self.last_synthetic,
                  "exercise": self.last_exercise, "typing": self.last_typing,
                  "history": self.history.records}
        try:
            Path(name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except (OSError, ValueError) as error:
            self.announce(f"Не удалось сохранить отчёт. {error}")
        else:
            self.announce("Отчёт сохранён. В нём только измерения и количество действий.")

    def poll(self):
        if self.synthetic_job is not None and self.synthetic_job.done():
            self.run_synthetic_check()
        now = time.monotonic()
        if self.live:
            self.live.tick(now)
        if self.camera:
            self.camera.preview = self.current_page == "setup" and self.surface is None and self.exercise is None and self.live is None
        observation = self.camera.snapshot() if self.camera and not self.camera_retired else None
        if observation and observation.timestamp > self.last_frame and 0 <= now - observation.timestamp < .35:
            self.latest, self.last_frame = observation, observation.timestamp
            self.runtime.record(observation, now)
            if self.typing_trial:
                self.typing_trial["runtime"].record(observation, now)
            if self.camera_check:
                self.camera_check.record(observation, now)
            if self.current_page == "setup":
                self.update_camera_preview(observation.frame)
            self.handle_frame(observation)
        elif now - self.last_frame >= .35:
            self.typing.camera_lost()
            self.smoother.reset()
        if self.exercise and not self.exercise.use_mouse and now - self.last_frame >= .35:
            self.exercise.observe(None, now)
        if self.run and self.surface:
            self.poll_surface(now)
        if self.camera_check and now - self.camera_check.started >= self.camera_check.duration:
            self.finish_camera_check(now)
        if now - self.last_status_update >= .50:
            self.update_camera_status()
            self.last_status_update = now

    def handle_frame(self, observation):
        if self.live:
            self.live.observe(observation, time.monotonic())
            return
        if self.surface:
            if self.surface.showing_result or self.surface_blurred is not None or not self.surface_has_focus():
                return
            if not self.calibration_started:
                if (observation.features is not None and not observation.closed and not any(observation.eye_closed)
                        and len(observation.features) == 10 and all(map(math.isfinite, observation.features))
                        and observation.quality >= .56 and observation.timestamp >= self.surface_opened):
                    self.calibration_ready_frames.append(observation.timestamp)
                else:
                    self.calibration_ready_frames.clear()
                return
            if not self.surface.accepts_samples(observation.timestamp):
                return
        if isinstance(self.run, AccuracyRun):
            self.run.consume(observation)
            return
        if self.run:
            self.run.consume(observation.features, observation.quality, observation.timestamp,
                             observation.closed or any(observation.eye_closed),
                             camera_message=observation.message, fps=observation.capture_fps)
            return
        if self.exercise and self.exercise.use_mouse:
            return
        if QApplication.applicationState() != Qt.ApplicationState.ApplicationActive:
            return
        if self.exercise and not self.exercise.isActiveWindow():
            return
        if not self.exercise and (self.current_page != "input" or self.windowHandle().screen() is not self.screen):
            self.typing.reset_gaze()
            return
        profile = self.game_profile if self.exercise else (self.practice_model or self.profile)
        if not profile:
            if self.exercise:
                self.deliver_game_observation(None, observation)
            return
        if not self.exercise and not self.keyboard_scope_matches:
            return
        position = None
        confidence = 0.0
        if observation.features is not None and (prediction := profile.model.predict(observation.features, observation.quality)):
            confidence = prediction.confidence
            if confidence >= MIN_CONFIDENCE:
                geo = self.screen.geometry()
                x, y = prediction.xy
                if self.last_prediction is None or observation.timestamp - self.last_prediction > .25:
                    self.smoother.reset()
                position = self.smoother.update(geo.x() + x*geo.width(), geo.y() + y*geo.height(),
                                                observation.timestamp - (self.last_prediction or observation.timestamp))
                self.last_prediction = observation.timestamp
        if self.exercise:
            if position:
                origin = self.exercise.mapToGlobal(QPoint(0, 0))
                position = (position[0] - origin.x(), position[1] - origin.y())
                if self.exercise.windowHandle().screen() is not self.screen:
                    position = None
            self.deliver_game_observation(position, observation)
        else:
            if position:
                viewport = self.page_scrolls["input"].viewport()
                if not viewport.rect().contains(viewport.mapFromGlobal(QPointF(*position).toPoint())):
                    position = None
            blink_confidence = max(confidence, observation.quality) if any(observation.eye_closed) else confidence
            self.typing.observe(position, blink_confidence, observation.timestamp,
                                blink=observation.closed, eye_closed=observation.eye_closed,
                                frame_quality=observation.quality)

    def deliver_game_observation(self, position, observation):
        self.exercise.observe(position, observation.timestamp, features=observation.features,
                              quality=observation.quality, eyes_closed=observation.closed or any(observation.eye_closed))

    def surface_has_focus(self):
        surface = self.surface
        handle = surface.windowHandle()
        target_screen = handle.screen() if handle else None
        return surface.isActiveWindow() and target_screen is not None and target_screen.name() == self.screen.name()

    def poll_surface(self, now):
        surface = self.surface
        if surface.showing_result:
            return
        if not self.surface_has_focus():
            if self.surface_blurred is None:
                self.surface_blurred = now
                self.calibration_ready_frames.clear()
                if isinstance(self.run, Calibration) and self.calibration_started and not self.run.paused:
                    self.run.toggle_pause(now)
            surface.camera_line = "Нажми на окно, чтобы продолжить."
            surface.update()
            return
        if self.surface_blurred is not None and isinstance(self.run, AccuracyRun):
            self.run.refocus(now)
        self.surface_blurred = None
        camera_recent = self.latest is not None and now - self.latest.timestamp < .6
        camera_message = self.latest.message if camera_recent else "От камеры нет свежих кадров."
        camera_fps = self.latest.capture_fps if camera_recent else None
        surface.camera_line = camera_message
        if camera_fps is not None:
            surface.camera_line += f"  •  {camera_fps:.0f} кадр/с"
        if not self.calibration_started:
            if not self.camera_enabled and self.latest is None:
                surface.set_target(None, "Камера выключена. Включи её в настройках.")
                surface.set_actions(("К настройке камеры", self.return_to_setup))
                return
            if self.camera and self.camera.error:
                surface.camera_line = str(self.camera.error)
            recent = [t for t in self.calibration_ready_frames if now - t <= .85]
            if len(recent) >= 3 and recent[-1] - recent[0] >= .065:
                self.calibration_started = True
                surface.details = ""
                surface.set_actions()
            else:
                surface.stage = "Проверка камеры"
                surface.details = "Можно смотреть спокойно и моргать. Сбор начнётся, когда камера увидит оба глаза."
                title = "Ищу оба глаза" if camera_recent else "Жду изображение с камеры"
                if now - self.surface_opened >= 5:
                    surface.details = "Вернись к настройкам, если изображение не появилось или глаза не видны."
                surface.set_target(None, title)
                return
        if surface.allow_pause and self.run.paused:
            surface.set_actions(("Продолжить", self.pause_calibration), ("Выйти", self.stop_action))
        else:
            surface.set_actions()
        self.advance_run(now)

    def advance_run(self, now):
        run = self.run
        run.tick(now)
        if isinstance(run, AccuracyRun):
            if run.done:
                if self.scoring is None:
                    self.surface.set_target(None, "Сравниваю методы на одних и тех же кадрах…")
                    self.scoring = self.workers.submit(run.report)
                    return
                if not self.scoring.done():
                    return
                try:
                    self.last_accuracy = self.scoring.result()
                except (ValueError, ArithmeticError, RuntimeError) as error:
                    self.close_surface()
                    self.announce(f"Сравнение не завершено. {error}")
                    return
                self.last_accuracy["runtime"] = dict(self.performance)
                self.last_accuracy["model_status"] = ("active" if run.profile is self.profile else
                                                      "refit" if self.profile else "research_candidate")
                self.last_accuracy["profile_revision"] = self.profile_revision(run.profile)
                self.last_accuracy["app_session"] = self.session
                normal = self.last_accuracy["active_model"].get("normal")
                shifted = self.last_accuracy["active_model"].get("head_shift")
                chunks = [f"{title} · средняя {result['mean_px']:.0f}, медиана {result['median_px']:.0f}, "
                          f"P90 {result['p90_px']:.0f} px · попадания {result['hit_rate']:.0%}"
                          for title, result in (("Обычная поза", normal), ("Смещение головы", shifted)) if result]
                coverage = self.last_accuracy["coverage"]
                chunks.append(f"Контрольные наблюдения {sum(coverage.values())}/{2 * self.last_accuracy['expected_per_pose']}")
                self.accuracy_summary.setText("\n".join(chunks))
                self.research.record_comparison(self.last_accuracy)
                self.research.tabs.setCurrentIndex(3)
                history_report = {
                    "profile_revision": self.last_accuracy["profile_revision"], "coverage": coverage,
                    "normal": normal, "head_shift": shifted, "moving": run.moving,
                    "algorithm": run.profile.model.algorithm, "camera_fps": self.performance.get("capture_fps"),
                    "measurement_session": self.last_accuracy.get("session"),
                    "expected_per_pose": self.last_accuracy["expected_per_pose"],
                }
                self.store_measurement("accuracy", history_report)
                self.research.set_accuracy_history(self.history.records["accuracy"])
                self.close_surface()
                self.navigate("research")
                self.page_scrolls["research"].verticalScrollBar().setValue(0)
                if normal and (normal["hit_rate"] < .60 or normal["median_px"] > .07 * self.size_px[0]):
                    self.typing.emergency_stop()
                    self.announce("В этой серии взгляд часто проходил мимо цели. Результат и покрытие записаны в отчёт.")
                else:
                    self.announce(self.accuracy_summary.text())
            else:
                message = ("Смести голову немного в сторону, продолжая смотреть на экран. Нажми пробел или кликни для продолжения."
                           if run.waiting else "Сопровождай цель взглядом" if run.moving else "")
                self.surface.set_target(run.target, message, run.progress(now), run.waiting,
                                        moving=run.moving and not run.waiting)
        elif run.status in ("passed", "failed"):
            self.finish_calibration()
        else:
            self.surface.paused = run.paused
            self.surface.stage = run.progress_text
            if run.game and run.role == "train":
                self.surface.stage = f"{GAMES[run.game][0]}  ·  {run.progress_text}"
            self.surface.set_target(run.target, run.message, run.progress, collected=run.completed)

    def update_camera_preview(self, frame):
        if isinstance(frame, QImage) and not frame.isNull():
            pixmap = QPixmap.fromImage(frame)
            self.preview.setPixmap(pixmap.scaled(self.preview.width(), self.preview.height(),
                Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def update_camera_status(self):
        active = self.latest and time.monotonic() - self.latest.timestamp < .35
        camera_error = self.camera and self.camera.error
        if camera_error:
            self.camera_toggle.setText("Повторить подключение")
        self.badge.setText("Камера видит взгляд" if active and self.latest.features is not None else
                           "Камера включена" if active else "Камера недоступна" if camera_error else
                           "Камера запускается" if self.camera_enabled else "Камера выключена")
        message = self.latest.message if active else self.camera.status if self.camera else "Камера выключена."
        if camera_error:
            message = str(camera_error)
        device_status = self.camera.fps_control_status if self.camera else ""
        self.camera_status.setText(f"{message} {device_status}".strip())
        if self.current_page == "input" and (self.profile or self.practice_model):
            self.check_keyboard_placement()
        if self.current_page == "setup" and not active:
            self.preview.clear()
            self.preview.setText("Нет изображения. " + message)
        self.performance = self.runtime.values()
        if active and self.latest.capture_size:
            self.performance["capture_size"] = self.latest.capture_size
        if active and self.latest.capture_fps is not None:
            self.performance["capture_fps"] = round(self.latest.capture_fps, 1)
        self.performance.update(cpu_pct_process=self.process.cpu_percent(),
                                rss_mib=round(self.process.memory_info().rss / 1024**2, 1))
        perf = self.performance
        self.metrics.setText(
            f"Камера {perf.get('capture_fps_median', perf['fps_median']):.1f} кадр/с · обработка P95 {perf['processing_ms_p95']:.1f} мс · "
            f"доставка P95 {perf['capture_to_ui_ms_p95']:.1f} мс · CPU {perf['cpu_pct_process']:.0f}% · "
            f"RAM {perf['rss_mib']:.0f} МиБ" if "fps_median" in perf else "Ожидание данных камеры")

    def closeEvent(self, event):
        geometry = self.normalGeometry() if self.isMaximized() or self.isFullScreen() else self.geometry()
        if geometry.isValid():
            self.settings.setValue("windowRect", geometry)
        self.closing = True
        self.stop_action()
        self.timer.stop()
        self.workers.shutdown(wait=False, cancel_futures=True)
        if self.camera and self.camera.isRunning():
            self.camera.stop()
            self.camera.finished.connect(self.close)
            event.ignore()
            return
        super().closeEvent(event)


def main(argv=None):
    parser = argparse.ArgumentParser(description="АААМоиГлаза")
    capture = parser.add_mutually_exclusive_group()
    capture.add_argument("--no-camera", dest="camera", action="store_false", help="открыть без камеры (по умолчанию)")
    capture.add_argument("--camera", action="store_true",
                         help="сразу включить камеру и MediaPipe Tasks с метриками Google")
    parser.set_defaults(camera=False)
    parser.add_argument("--games", action="store_true", help="открыть страницу игр и тренировки")
    args = parser.parse_args(argv)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("АААМоиГлаза")
    app.setOrganizationName("AAAMoiGlaza")
    window = MainWindow(camera_enabled=args.camera)
    if args.games:
        window.navigate("training")
    window.show()
    return app.exec()
