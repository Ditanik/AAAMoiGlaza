import json
import sys
from hashlib import sha256
from queue import Empty
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QComboBox,
    QCheckBox,
    QSpinBox,
    QDoubleSpinBox,
    QVBoxLayout,
    QHBoxLayout,
    QTabWidget,
    QFormLayout,
    QScrollArea,
    QSizePolicy,
    QMessageBox,
)

from .camera import HOME
from .runtime import BASE, OV, GF, Worker
from .stage import Stage, SCENARIOS, MODES, LIVE, CAL
from .calibration import train, fit_paths, predict
from .personal import PERSONAL, fit_personal,TRAIN
from . import seating, transfer
from .evidence import paired_reports, zoom_reports
from .head import HEAD, FULL, HEAD_TEST, TARGETS, compensated, verify,mismatch
from .precision import ZOOM_TASK, RELATIVE
from .metrics import summarize
from .pointer import Pointer
from .fixfilter import GazeFilter
from .history import History

PILOT="Указатель по направлению"
PRACTICE="Свободное управление"

def combo(items):
    widget = QComboBox()
    widget.addItems(items)
    return widget


def button(text, action):
    b = QPushButton(text)
    b.clicked.connect(action)
    return b


def display_name(screen):
    """Qt may replace a model name with the Windows device name after hotplug."""
    if sys.platform=="win32":
        import ctypes as ct
        from ctypes import wintypes as wt
        class Info(ct.Structure):
            _fields_ = [("size",wt.DWORD),("monitor",wt.RECT),("work",wt.RECT),
                        ("flags",wt.DWORD),("device",wt.WCHAR*32)]
        user = ct.WinDLL("user32")
        user.MonitorFromPoint.argtypes=[wt.POINT,wt.DWORD]
        user.MonitorFromPoint.restype=wt.HANDLE
        user.GetMonitorInfoW.argtypes=[wt.HANDLE,ct.POINTER(Info)]
        pos = screen.geometry().topLeft()
        handle = user.MonitorFromPoint(wt.POINT(pos.x()+1,pos.y()+1),0)
        info=Info()
        info.size=ct.sizeof(Info)
        if handle and user.GetMonitorInfoW(handle,ct.byref(info)):
            return info.device
    return screen.name()


def preview(label, image, width, height):
    if not image.size:
        label.clear()
        return
    ratio = min(width / image.shape[1], height / image.shape[0])
    img = cv2.resize(image, None, fx=ratio, fy=ratio)
    q = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format.Format_BGR888)
    label.setPixmap(QPixmap.fromImage(q))


class Lab(QWidget):
    def __init__(self):
        super().__init__()
        self.worker = self.stage = self.latest = None
        self.profile = None
        self.pointer = None
        self.setWindowTitle("АААМоиГлаза  /  Калибровка и игры")
        self.resize(1080, 710)
        main = QVBoxLayout(self)
        main.setContentsMargins(18,14,18,16)
        main.setSpacing(10)
        top = QHBoxLayout()
        title = QLabel("Мой взгляд")
        title.setObjectName("title")
        top.addWidget(title)
        top.addStretch()
        self.camera = QSpinBox()
        self.camera.setRange(0, 20)
        self.camera.setPrefix("Камера № ")
        self.descriptions = {
            BASE: "Радужки и геометрия лица • Face Landmarker • штатная «Поза + стабильность» или общая калибровка.",
            OV: "gaze-estimation-adas-0002 • направление взгляда по двум глазам и позе головы • общая калибровка.",
            GF: "MGazeNet • 258 признаков • только для некоммерческих исследований (CC BY-NC-SA 4.0).",
            PERSONAL:"Один проход: радужки, поза, изображение глаз и нейросети. После обучения — 9 новых целей и автоматическое сравнение.",
        }
        try:
            from .community import ENGINES

            self.descriptions.update(
                {k: "Экспериментальный адаптер • см. COMMUNITY.md" for k in ENGINES}
            )
        except ImportError:
            pass
        self.engine = combo(self.descriptions.keys())
        self.device = combo(["CPU"])
        self.toggle = button("Включить камеру", self.switch)
        self.toggle.setObjectName("primary")
        self.hd = QCheckBox("HD")
        self.gf = QCheckBox("GazeFollower 1 · только исследования")
        from importlib.util import find_spec
        self.gf.setChecked(find_spec("MNN") is not None and (HOME/"gazefollower-1.1.1-base.mnn").exists())
        for item in (self.camera, self.engine, self.device, self.toggle):
            top.addWidget(item)
        main.addLayout(top)
        options = QHBoxLayout()
        options.addWidget(self.hd)
        options.addWidget(self.gf)
        self.cursor_button = button("Курсор Windows • после проверки",self.cursor)
        self.cursor_button.setEnabled(False)
        advanced = QWidget()
        advanced_form = QFormLayout(advanced)
        advanced_form.addRow(options)
        self.description = QLabel()
        self.description.setWordWrap(True)
        advanced_form.addRow(self.description)
        self.status = QLabel(
            "Выберите движок и включите камеру. Обработка локальная, без записи видео."
        )
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setObjectName("status")
        main.addWidget(self.status)
        self.tabs = QTabWidget()
        viewport = QScrollArea()
        viewport.setWidgetResizable(True)
        viewport.setWidget(self.tabs)
        main.addWidget(viewport,1)
        setup = QWidget()
        self.tabs.addTab(setup, "Калибровка")
        row = QHBoxLayout(setup)
        row.setSpacing(20)
        left = QVBoxLayout()
        row.addLayout(left, 1)
        self.image = QLabel("Включите камеру для калибровки\n\nИгры с мышью доступны сразу")
        self.image.setObjectName("preview")
        self.image.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Expanding)
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left.addWidget(self.image, 1)
        eyes = QHBoxLayout()
        self.eyes = [QLabel(), QLabel()]
        for label in self.eyes:
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            eyes.addWidget(label)
        left.addLayout(eyes)
        self.stats = QLabel("Кадры обрабатываются на этом компьютере.\nПрограмма не записывает видео.")
        self.stats.setMinimumHeight(98)
        left.addWidget(self.stats)
        form = QFormLayout()
        row.addLayout(form, 1)
        self.protocol = combo([])
        self.mode = combo(MODES[:4])
        self.saved = QLabel()
        self.saved.setWordWrap(True)
        advanced_form.addRow("Протокол", self.protocol)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(10)
        guide = QLabel("1   Настройте взгляд")
        guide.setObjectName("heading")
        form.addRow(guide)
        form.addRow("Маршрут", self.mode)
        self.stimulus = combo(["Точка", "Прыгающий шарик", "Шарик и блоки • автоплатформа"])
        self.stimulus.setToolTip("Смотрите на шарик. Данные собираются только после остановки.")
        form.addRow("Мишень",self.stimulus)
        self.stimulus_label = form.labelForField(self.stimulus)
        self.route_tip = QLabel()
        self.route_tip.setWordWrap(True)
        form.addRow(self.route_tip)
        self.calibrate = button("Начать калибровку", self.new_calibration)
        self.calibrate.setObjectName("primary")
        form.addRow(self.calibrate)
        self.add_pose = button("Дополнить профиль • ещё одна посадка",self.append_pose)
        form.addRow(self.add_pose)
        self.pose_info = QLabel()
        self.pose_info.setWordWrap(True)
        form.addRow(self.pose_info)
        self.rollback = button("Вернуть предыдущую калибровку",self.restore_previous)
        form.addRow(self.rollback)
        self.ai_check = button("Уточнить края и посадку • 5 точек",self.refine)
        form.addRow(self.ai_check)
        self.undo_edges = button("Сбросить уточнение",self.load)
        form.addRow(self.undo_edges)
        self.undo_edges.hide()
        self.realign = button("Повторная привязка • прежняя посадка",lambda:self.begin(HEAD))
        self.full_head = button("24 фиксации • с поворотами и ×5",lambda:self.begin(FULL))
        self.relative = button("От центра к цели • проверка с поправкой центра",lambda:self.begin(RELATIVE))
        self.pilot_button=button("Указатель по направлению • 6 целей",lambda:self.begin(PILOT))
        form.addRow(self.relative)
        advanced_form.addRow(self.full_head)
        advanced_form.addRow(self.realign)
        form.addRow(self.saved)
        guide = QLabel("2   Проверьте результат")
        guide.setObjectName("heading")
        form.addRow(guide)
        form.addRow(button("Проверить на новых целях",lambda:self.begin(SCENARIOS[0])))
        self.smooth = QCheckBox("Сглаживание")
        self.smooth.setChecked(True)
        self.show_raw = QCheckBox("Также исходная точка")
        form.addRow(self.smooth,self.show_raw)
        form.addRow(button(LIVE, lambda: self.begin(LIVE)))
        self.center_live = button("Уточнить центр и открыть живой просмотр",self.center_preview)
        form.addRow(self.center_live)
        form.addRow(self.cursor_button)
        advanced_form.addRow(QLabel("Для см и градусов заполните все три поля:"))
        self.physical = []
        for name in ("Ширина экрана", "Высота экрана", "До глаз"):
            field = QDoubleSpinBox()
            field.setRange(0, 500)
            field.setSuffix(" см")
            field.setSpecialValueText("не задано")
            self.physical.append(field)
            advanced_form.addRow(name, field)
        self.scenario = combo(SCENARIOS)
        advanced_form.addRow("Опыт", self.scenario)
        advanced_form.addRow(button("Запустить измерение", lambda: self.begin(self.scenario.currentText())))
        self.games = QWidget()
        games = QVBoxLayout(self.games)
        games.setContentsMargins(28,24,28,24)
        games.setSpacing(14)
        heading = QLabel("Игры на весь экран")
        heading.setObjectName("heading")
        games.addWidget(heading)
        self.game_key = None
        self.game_input = combo(["Мышь • без камеры", "Взгляд • без обучения",
                                 "Калибровка по мячу • дообучить личную нейросеть"])
        games.addWidget(self.game_input)
        self.ball = button("Прыгающий шарик",lambda:self.play(False))
        self.blocks = button("Разбейте блоки",lambda:self.play(True))
        for action, text in ((self.ball,"Следите за мячом, пока он отскакивает от краёв. Держите указатель рядом с ним."),
                             (self.blocks,"В обычной игре управляйте платформой. При калибровке следите только за мячом.")):
            action.setObjectName("primary")
            games.addWidget(action)
            games.addWidget(QLabel(text))
        self.game_summary = QLabel("После выхода здесь появится результат игры.")
        self.game_summary.setWordWrap(True)
        self.game_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.game_summary.setObjectName("status")
        games.addWidget(self.game_summary)
        games.addStretch()
        note = QLabel("Для обучения выберите «Калибровка по мячу» и следите за ним. Платформа двигается сама. "
                      "Esc — закончить и решить, использовать ли примеры. Другие режимы не обучают сеть.")
        note.setWordWrap(True)
        games.addWidget(note)
        self.tabs.addTab(self.games,"Игры")
        self.history = History()
        self.controls = QWidget()
        controls = QFormLayout(self.controls)
        self.tabs.addTab(self.controls, "Управление и обучение")
        controls.addRow(self.pilot_button)
        self.speed = QSpinBox()
        self.speed.setRange(20,100)
        self.speed.setValue(50)
        self.speed.setSuffix(" %")
        self.gesture = combo(["Выключена", "Долгое моргание • от 0,5 с", "Долгое моргание • от 0,8 с"])
        controls.addRow("Скорость указателя",self.speed)
        self.hold_radius = QSpinBox()
        self.hold_radius.setRange(0,200)
        self.hold_radius.setSingleStep(10)
        self.hold_radius.setValue(90)
        self.hold_radius.setSuffix(" px")
        self.hold_radius.setSpecialValueText("Выкл. • остановка в центре экрана")
        controls.addRow("Зона у курсора",self.hold_radius)
        self.tune_y = QCheckBox("Настроить вверх и вниз после центра • 2 точки, Enter — пропустить")
        self.tune_y.setChecked(True)
        controls.addRow(self.tune_y)
        controls.addRow("ЛКМ",self.gesture)
        controls.addRow(button("Свободное управление • начать в тренажёре", lambda:self.begin(PRACTICE)))
        controls.addRow(QLabel("Смотрите на цель, затем на курсор для остановки. Зона 0 — старый режим.\n"
            "Для ЛКМ остановитесь на полсекунды, закройте оба глаза и откройте их.\n"
            "После 4 целей: F6 → подтверждение → 60 секунд в Windows. Esc, F8 или мышь — стоп."))
        self.learning = QCheckBox("Дообучать личную нейросеть при калибровке до выхода из программы")
        self.use_net = QCheckBox("Добавить 25% прогноза нейросети в свободном управлении")
        self.net = None
        self.net_info = QLabel()
        self.net_info.setWordWrap(True)
        controls.addRow(self.learning)
        controls.addRow(QLabel("Локально сохраняются веса, числовые признаки фиксаций и координаты целей.\n"
                               "Проверка показывает точность отдельно. Снимки не записываются."))
        controls.addRow(self.use_net)
        controls.addRow(self.net_info)
        controls.addRow(button("Удалить личную сеть и данные обучения для этих настроек", self.delete_net))
        self.transfer_button = button("Опыт • общая сеть MPIIFaceGaze",self.quick_check)
        advanced_form.addRow(self.transfer_button)
        installed = (HOME/transfer.FILENAME).is_file()
        info = ("MPIIFaceGaze установлена. Пять точек для настройки и девять для проверки.\n"
                "Эксперимент не меняет профиль и не управляет курсором." if installed else
                "Общая сеть не установлена. Как получить веса: PRETRAIN.md.")
        self.transfer_button.setEnabled(installed)
        self.transfer_button.setToolTip(info+"\nТолько для некоммерческих исследований.")
        self.ai_check.setToolTip("Для существующего профиля. Поправка действует до смены профиля или выхода.")
        self.learning.toggled.connect(self.refresh_net)
        self.use_net.toggled.connect(self.disarm)
        self.tabs.addTab(advanced, "Настройки и опыты")
        self.tabs.addTab(self.history, "История")
        self.engine.currentIndexChanged.connect(self.configure)
        self.mode.currentTextChanged.connect(self.route_changed)
        for control in (self.protocol, self.mode, self.device):
            control.currentIndexChanged.connect(self.load)
        self.camera.valueChanged.connect(self.load)
        self.gf.toggled.connect(self.load)
        self.hd.toggled.connect(self.load)
        self.configure()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(16)

    def route_changed(self, route):
        long_route = route == seating.ROUTE
        self.realign.setEnabled(not long_route)
        self.route_tip.setText(
            "7 раундов по 9 точек. Двигайтесь как удобно. Смена позы по желанию. P — пауза." if long_route else
            "Следите за мишенью без поворотов головы. Сбор идёт в движении." if route == MODES[3] else
            "Смотрите в центр остановившейся мишени. Между точками можно двигаться. Пробел — повтор.")
        self.calibrate.setText("Новая калибровка • 7 положений" if long_route else
                               "Новая калибровка • заменить профиль" if self.engine.currentText()==PERSONAL
                               else "Начать калибровку")

    def configure(self):
        name = self.engine.currentText()
        personal = name==PERSONAL
        self.ai_check.setVisible(personal)
        self.transfer_button.setVisible(personal)
        self.tabs.setTabVisible(self.tabs.indexOf(self.controls),personal)
        for w in (self.hd,self.gf,self.cursor_button,self.realign,self.full_head,self.relative,self.center_live,self.pilot_button,self.stimulus,self.stimulus_label):
            w.setVisible(personal)
        self.scenario.clear()
        self.scenario.addItems(SCENARIOS+([RELATIVE,HEAD_TEST,ZOOM_TASK] if personal else []))
        self.hd.setChecked(personal)
        self.mode.clear()
        self.mode.addItems([MODES[4],*MODES[:3],MODES[5]] if personal else MODES[:4])
        self.route_changed(self.mode.currentText())
        self.description.setText(self.descriptions[name])
        self.device.clear()
        self.device.addItem("CPU")
        if name == OV:
            try:
                from openvino import Core

                self.device.addItems([s for s in Core().available_devices if s.startswith("GPU")])
            except Exception:
                pass
        self.protocol.clear()
        self.protocol.addItem("Персональная модель" if personal else "Общий Ridge")
        if name == BASE:
            self.protocol.addItem("Штатный AAAMoiGlaza")
        elif name == GF:
            self.protocol.addItem("Штатный GazeFollower SVR")
        elif name == "gazetrack":
            self.protocol.addItem("Gazetrack · полином LOO")
        if name == "gazetrack":
            self.description.setText(
                "Экспериментальный ETH-XGaze ResNet-18. Нужен разрешённый локальный GAZETRACK_WEIGHTS, см. COMMUNITY.md."
            )
            try:
                import torch

                if torch.cuda.is_available():
                    self.device.addItem("CUDA")
            except ImportError:
                pass
        if name == "gazemap":
            self.description.setText(
                "Только некоммерческие исследования. Нужны веса GazeMap и исходная геометрия MPIIGaze, см. COMMUNITY.md."
            )
        self.load()

    def key(self):
        screen = self.screen()
        scale = screen.devicePixelRatio()
        size = screen.size()
        settings = dict(
            version=1,
            engine=self.engine.currentText(),
            device=self.device.currentText(),
            camera=self.camera.value(),
            display=display_name(screen),
            screen=[round(size.width() * scale), round(size.height() * scale)],
            protocol=self.protocol.currentText(),
            route=self.mode.currentText(),
        )
        if self.engine.currentText()==PERSONAL:
            settings.update(version=2,with_gf=self.gf.isChecked(),hd=self.hd.isChecked())
        return settings

    def path(self):
        digest = sha256(json.dumps(self.key(), sort_keys=True).encode()).hexdigest()
        return HOME / f"profile-{digest}.json"

    def center_preview(self):
        if self.stage:
            return
        self.begin(LIVE)
        if self.stage:
            from .calibration import Fixation
            self.stage.live_fix = Fixation(monotonic())

    def new_calibration(self):
        if self.stage:
            return
        if self.engine.currentText()==PERSONAL and self.path().exists():
            if QMessageBox.question(self,"Новая калибровка",
                    "После сбора заменить весь профиль этого маршрута? Чтобы сохранить посадки, "
                    "выберите «Нет», затем «Дополнить профиль». Личная сеть хранится отдельно.",
                    QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:
                return
        self.begin(CAL)

    def append_pose(self):
        if self.stage or not self.add_pose.isEnabled():
            return
        self.begin(CAL,append=True)

    def restore_previous(self):
        if self.stage:
            return
        if QMessageBox.question(self,"Вернуть профиль","Поменять текущий профиль с предыдущим? "
                "Личная сеть не изменится.",QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes:
            try:
                self.save_profile(json.loads(self.path().with_suffix(".previous.json").read_bytes()))
            except (OSError,ValueError,TypeError,KeyError) as error:
                QMessageBox.warning(self,"Профиль",str(error))

    def load(self):
        self.disarm()
        self.undo_edges.hide()
        self.refresh_net()
        self.cursor_button.setEnabled(False)
        self.profile = None
        personal = self.engine.currentText()==PERSONAL
        self.add_pose.setVisible(personal and self.mode.currentText()!=seating.ROUTE)
        self.add_pose.setEnabled(False)
        self.pose_info.setVisible(personal)
        self.pose_info.clear()
        self.rollback.setVisible(personal and self.path().with_suffix(".previous.json").exists())
        try:
            path = self.path()
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                from .profile_check import validate
                validate(data,self.key())
                self.profile = data
                if personal:
                    count = 1+len(data["model"].get("sessions",[]))
                    self.add_pose.setEnabled(self.mode.currentText()!=seating.ROUTE)
                    self.pose_info.setText("В длинном маршруте меняйте посадку между раундами."
                        if self.mode.currentText()==seating.ROUTE else
                        f"Серий: {count}. Добавьте по одной ближе к экрану и откинувшись. "
                        "Используются первая и пять последних серий.")
        except (OSError, ValueError, TypeError, KeyError):
            self.saved.setText("Ошибка профиля. Повторите калибровку.")
            return
        self.saved.setText(
            "Профиль загружен. Проверьте на новых целях."
            if self.profile
            else "Для выбранных настроек нужна калибровка."
        )

    def net_path(self):
        return self.path().with_suffix(".neural.json")

    def restore_setup(self):
        """Only camera and appearance preferences; never enable input or training."""
        self.engine.setCurrentText(PERSONAL)
        try:
            data = json.loads((HOME/"last-setup.json").read_text(encoding="utf-8"))
            if not isinstance(data,dict):
                return
            if not isinstance(data.get("engine"),str) or self.engine.findText(data["engine"])<0:
                return
            for field in ("engine","device","protocol","mode","stimulus"):
                chooser = getattr(self,field)
                value = data.get(field)
                if isinstance(value,str) and chooser.findText(value)>=0:
                    chooser.setCurrentText(value)
            if type(data.get("camera")) is int and 0<=data["camera"]<=20:
                self.camera.setValue(data["camera"])
            if self.engine.currentText()==PERSONAL:
                if type(data.get("hd")) is bool:
                    self.hd.setChecked(data["hd"])
                if data.get("gf") is False:
                    self.gf.setChecked(False)
        except (OSError,ValueError):
            pass

    def remember_setup(self):
        data = {field:getattr(self,field).currentText()
                for field in ("engine","device","protocol","mode","stimulus")}
        data.update(camera=self.camera.value(),gf=self.gf.isChecked(),hd=self.hd.isChecked())
        try:
            HOME.mkdir(exist_ok=True,parents=True)
            path = HOME/"last-setup.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data),encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass

    def refresh_net(self):
        self.disarm()
        path = self.net_path()
        keep = self.use_net.isChecked() and path == getattr(self,"loaded_net_path",None)
        self.loaded_net_path = path
        self.net = None
        self.use_net.setChecked(False)
        self.use_net.setEnabled(False)
        if self.engine.currentText()!=PERSONAL:
            return
        try:
            from .neural import load
            self.net = load(path)
            self.use_net.setEnabled(self.net is not None)
            self.use_net.setChecked(keep and self.net is not None)
            self.net_info.setText(f"Личная сеть • серий на этом экране с этими настройками: {self.net.count if self.net else 0}. "
                + ("При калибровке сеть обучается." if self.learning.isChecked() else "При обычной калибровке сеть не обучается."))
        except (OSError,ValueError,TypeError,KeyError) as e:
            self.net_info.setText(f"Нейросеть недоступна: {e}")

    def train_net(self, groups, targets):
        if not self.learning.isChecked():
            return
        try:
            from .neural import learn
            learn(self.net_path(),groups,targets)
            self.refresh_net()
        except Exception as e:
            self.net_info.setText(f"Не удалось дообучить нейросеть: {e}")

    def delete_net(self):
        self.disarm()
        path = self.net_path()
        if QMessageBox.question(self,"Удаление","Удалить веса и обучающие фиксации для этих настроек?",
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes:
            try:
                path.unlink(missing_ok=True)
                self.learning.setChecked(False)
                self.refresh_net()
            except OSError as e:
                self.net_info.setText(str(e))

    def switch(self):
        self.disarm()
        self.cursor_button.setEnabled(False)
        if self.worker:
            self.worker.request_stop()
            self.toggle.setEnabled(False)
            self.status.setText("Освобождаем камеру…")
            return
        self.worker = Worker(
            self.camera.value(), self.engine.currentText(), self.device.currentText(),
            self.gf.isChecked(),self.hd.isChecked()
        )
        self.worker.start()
        self.status.setText("Подготовка камеры… При первом запуске загрузятся модели распознавания.")
        self.toggle.setText("Остановить / сменить движок")
        for w in (self.camera, self.engine, self.device,self.gf,self.hd):
            w.setEnabled(False)

    def refine(self):
        if self.stage or self.engine.currentText()!=PERSONAL:
            return
        if not self.profile or self.profile["key"]!=self.key():
            self.load()
        if not self.profile:
            QMessageBox.information(self,"Уточнение","Сначала создайте профиль для этого экрана.")
            return
        if not self.worker or not self.latest or monotonic()-self.latest.t>.5 or self.latest.features is None:
            QMessageBox.information(self,"Камера","Включите камеру и проверьте видимость глаз.")
            return
        from .personal import EDGE_POINTS
        self.disarm()
        self.cursor_button.setEnabled(False)
        self.stage = Stage(self,CAL,0,self.profile,self.smooth.isChecked())
        self.stage.targets = EDGE_POINTS
        self.stage.refining = True
        self.stage.setScreen(self.screen())
        self.stage.setGeometry(self.screen().geometry())
        self.stage.showFullScreen()

    def quick_check(self):
        if self.stage or self.engine.currentText()!=PERSONAL:
            return
        if (not self.worker or not self.latest or monotonic()-self.latest.t>.5
                or self.latest.features is None):
            QMessageBox.information(self,"Камера","Включите камеру и проверьте видимость глаз.")
            return
        try:
            network = transfer.load(HOME/transfer.FILENAME)
        except (OSError,ValueError,TypeError) as error:
            QMessageBox.warning(self,"Общая сеть",str(error))
            return
        self.disarm()
        self.cursor_button.setEnabled(False)
        from .personal import ANCHORS
        self.stage = Stage(self,CAL,0,None,self.smooth.isChecked())
        self.stage.targets = ANCHORS
        self.stage.public_base = network
        self.stage.setScreen(self.screen())
        self.stage.setGeometry(self.screen().geometry())
        self.stage.showFullScreen()

    def game_result(self,text):
        self.game_summary.setText(text)

    def review_game(self,samples):
        if (getattr(self,"closing",False) or self.game_input.currentIndex()!=2
                or self.game_key!=self.key() or not self.profile
                or self.profile["key"]!=self.game_key):
            return
        from .game_fit import prepare
        from .neural import learn
        try:
            groups,targets = prepare(samples,self.profile["model"])
            answer = QMessageBox.question(self,"Сохранить обучение?",
                f"Пригодных областей: {len(groups)}. Считаем, что вы следили за мячом. "
                "Если часто отвлекались, выберите «Нет» — примеры будут удалены. "
                "Дообучить личную сеть на этом устройстве?",
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
            if answer!=QMessageBox.StandardButton.Yes or self.game_key!=self.key():
                self.game_summary.setText(self.game_summary.text()+"\nПримеры отклонены.")
                return
            count = learn(self.net_path(),groups,targets)
            self.use_net.setChecked(False)
            self.refresh_net()
            message = (f"Личная сеть обучена • серий: {count}. Сравните её с основным профилем "
                       "через «Проверить на новых целях». Подмешивание отключено.")
        except (ValueError,ArithmeticError,OSError,TypeError,KeyError,np.linalg.LinAlgError) as error:
            message = f"Сеть не обновлена: {error}"
        self.game_summary.setText(self.game_summary.text()+"\n"+message)
        QMessageBox.information(self,"Калибровка по мячу",message)

    def play(self, blocks):
        if self.stage:
            return
        self.disarm()
        mouse = self.game_input.currentIndex()==0
        training = self.game_input.currentIndex()==2
        if not mouse:
            if self.engine.currentText()!=PERSONAL:
                QMessageBox.information(self,"Игры","Выберите движок «Мой взгляд».")
                return
            if not self.profile or self.profile.get("key") != self.key():
                self.load()
            if not self.profile:
                QMessageBox.information(self,"Игры","Выберите маршрут с сохранённым профилем или пройдите калибровку.")
                return
            if (not self.worker or self.worker.error or not self.worker.is_alive()
                    or not self.latest or monotonic()-self.latest.t>.5
                    or self.latest.features is None):
                QMessageBox.information(self,"Игры","Включите камеру и проверьте, что видны оба глаза.")
                return
            warning = mismatch(self.profile["model"],self.latest.features)
            if warning:
                QMessageBox.information(self,"Положение головы",warning)
                return
        if training:
            self.game_key = self.key()
            if QMessageBox.question(self,"Калибровка по мячу",
                    "Смотрите на мяч всю игру: его положение считается точкой вашего взгляда. "
                    "Платформа автоматическая. Играйте около минуты, затем нажмите Esc. "
                    "До подтверждения примеры остаются в памяти. Обучается только личная нейросеть. Начать?",
                    QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes or self.game_key!=self.key():
                return
        from .arcade import Arcade
        self.stage = Arcade(self,None if mouse else self.profile,blocks,mouse)
        self.stage.training = training
        self.stage.setScreen(self.screen())
        self.stage.setGeometry(self.screen().geometry())
        self.stage.showFullScreen()

    def disarm(self):
        if self.pointer:
            if self.pointer.drive:
                self.cursor_button.setEnabled(False)
            self.pointer.stop()
            self.pointer = None
        self.cursor_button.setText("Прямое наведение Windows • без кликов")

    def trial(self,drive):
        self.disarm()
        worker = self.worker
        settings = self.key()
        if sys.platform!="win32" or self.screen()!=QApplication.primaryScreen():
            QMessageBox.information(self,"Курсор","Нужен основной экран Windows.")
            return
        mode = "С РЕАЛЬНЫМИ КЛИКАМИ ЛКМ при долгом моргании" if drive.duration else "без кликов"
        brake = "на курсор" if drive.steer.hold_radius else "в центр"
        answer = QMessageBox.question(self,"Проба на 60 секунд",
            f"Включить курсор Windows {mode}?\nЭто эксперимент. Возможны ошибки. "
            f"Для запуска смотрите в центр полсекунды. Для остановки смотрите {brake}. F8, Esc или мышь — выход.",
            QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
        if (answer!=QMessageBox.StandardButton.Yes or not worker or worker is not self.worker
                or worker.done.is_set() or self.stage or self.key()!=settings or not self.profile
                or self.profile["key"]!=settings or self.screen()!=QApplication.primaryScreen()):
            return
        self.pointer = Pointer((0,0,*settings["screen"]),drive=drive)
        self.tabs.setCurrentIndex(0)
        if not self.pointer.start():
            self.saved.setText(self.pointer.reason)
            self.disarm()
        else:
            self.cursor_button.setText("Остановить • Esc / F8")
            self.cursor_button.setEnabled(True)

    def cursor(self):
        if self.pointer:
            self.disarm()
            return
        if (not self.worker or not self.profile or not self.cursor_button.isEnabled()
                or self.profile["key"]!=self.key() or self.stage):
            return
        if self.screen()!=QApplication.primaryScreen():
            QMessageBox.information(self,"Курсор","Используйте основной экран Windows.")
            return
        answer = QMessageBox.question(self,"Управление взглядом",
            "Включить перемещение курсора без кликов? Остановка: F8, Esc или движение мышью.",
            QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
        if answer!=QMessageBox.StandardButton.Yes or not self.worker or not self.cursor_button.isEnabled():
            return
        self.cursor_filter = GazeFilter()
        self.pointer = Pointer((0,0,*self.key()["screen"]))
        if self.pointer.start():
            self.cursor_button.setText("Остановить курсор • Esc / F8")
        else:
            self.saved.setText(self.pointer.reason)
            self.disarm()

    def poll(self):
        worker = self.worker
        if not worker:
            return
        try:
            if worker.error or not worker.is_alive():
                self.disarm()
                self.cursor_button.setEnabled(False)
                if self.stage and not getattr(self.stage,"mouse",False):
                    self.stage.close()
                self.status.setText(worker.error or "Камера остановлена")
                if not worker.is_alive():
                    self.worker = self.latest = None
                    for w in (self.camera, self.engine, self.device, self.toggle,self.hd,self.gf):
                        w.setEnabled(True)
                    self.toggle.setText("Включить камеру")
                    for label in (self.stats, *self.eyes):
                        label.clear()
                    self.image.setText("Камера выключена")
                return
            for _ in range(4):
                try:
                    s = worker.queue.get_nowait()
                except Empty:
                    break
                self.latest = s
                if self.stage:
                    self.stage.consume(s)
                elif not worker.done.is_set():
                    if self.pointer and self.pointer.drive:
                        self.pointer.drive.consume(s)
                    elif self.pointer:
                        valid = s.features is not None and not mismatch(self.profile["model"],s.obs.features)
                        xy = predict(self.profile["model"],s.features) if valid else None
                        self.pointer.update(s.t,self.cursor_filter.update(s.t,xy))
                    self.show_sample(s)
            if self.pointer:
                if self.profile["key"]!=self.key() or self.screen()!=QApplication.primaryScreen():
                    self.disarm()
                    self.cursor_button.setEnabled(False)
                else:
                    self.pointer.tick(monotonic())
                    self.saved.setText(self.pointer.reason)
                    if not self.pointer.active:
                        self.disarm()
            if self.stage:
                self.stage.tick(monotonic())
        except Exception as e:
            self.disarm()
            if self.stage:
                self.stage.close()
            self.status.setText(f"Ошибка опыта: {e}")
            worker.request_stop()
            worker.error = self.status.text()

    def show_sample(self, s):
        self.status.setText(
            "Готово • "
            + (
                s.obs.message
                if s.features is not None or not s.obs.features
                else "движок не получил признаков"
            )
        )
        preview(self.image, cv2.flip(s.frame, 1), 440, 310)
        for i, label in enumerate(self.eyes):
            if s.eyes:
                preview(label, s.eyes[i], 170, 80)
            else:
                label.clear()
        h, w = s.frame.shape[:2]
        pose = (
            "—"
            if not s.obs.features
            else " / ".join(f"{n:.1f}°" for n in np.degrees(s.obs.features[4:7]))
        )
        light = cv2.cvtColor(s.frame[::8, ::8], cv2.COLOR_BGR2GRAY).mean()
        self.stats.setText(
            f"{w} × {h}   •   камера {s.fps:.1f} FPS   •   анализ {s.obs.fps:.1f} Гц\n"
            f"Задержка {s.latency:.1f} мс   •   CPU {s.cpu:.0f}%   •   {s.ram:.0f} МиБ\n"
            f"Яркость {light:.0f}/255   •   качество {s.obs.quality:.0%}\n"
            f"Поворот / наклон / крен: {pose}"
        )
        if self.engine.currentText()==PERSONAL and s.eyes:
            width = min(eye.shape[1] for eye in s.eyes)/1.7
            levels = [float(eye.mean()) if eye.size else 0 for eye in s.eyes]
            tip = "Подвиньтесь немного ближе" if width<25 else (
                "Добавьте свет спереди" if 0<s.fps<12 else "Держите голову удобно")
            if max(levels)>2*min(levels):
                tip = "Выровняйте свет на обоих глазах"
            self.stats.setText(self.stats.text()+f"\nГлаз ≈ {width:.0f} px   •   {tip}")
            if self.profile and s.features is not None:
                warning = mismatch(self.profile["model"],s.obs.features)
                if warning:
                    self.status.setText(warning+" При необходимости повторите калибровку.")

    def begin(self, task, append=False):
        if self.stage:
            return
        if task == HEAD and self.mode.currentText() == seating.ROUTE:
            return
        if task==FULL:
            self.mode.setCurrentIndex(0)
        if (self.engine.currentText()!=PERSONAL or task==CAL or not self.profile
                or self.key()!=self.profile.get("key")
                or task==HEAD and "edge_map" in self.profile["model"]):
            self.load()
        self.disarm()
        if append and (not self.profile or not self.add_pose.isEnabled()):
            QMessageBox.information(self,"Профиль","Не удалось загрузить исходный профиль. Добавление отменено.")
            return
        if task in (SCENARIOS[0],HEAD,FULL,HEAD_TEST):
            self.cursor_button.setEnabled(False)
        if (
            not self.worker
            or not self.latest
            or monotonic() - self.latest.t > 0.5
            or self.latest.features is None
        ):
            QMessageBox.information(
                self, "Камера", "Нужен свежий кадр с открытыми глазами. Проверьте предпросмотр."
            )
            return
        if self.protocol.currentIndex() > 0 and self.mode.currentIndex() == 3:
            QMessageBox.information(self, "Маршрут", "Для движения выберите общий Ridge.")
            return
        if task not in (CAL,FULL) and not self.profile:
            QMessageBox.information(
                self, "Профиль", "Сначала выполните калибровку для этих настроек."
            )
            return
        if task in (HEAD,ZOOM_TASK,PRACTICE) and self.engine.currentText()==PERSONAL:
            from .head import direction_mismatch
            check_pose = direction_mismatch if task==PRACTICE else mismatch
            warning=check_pose(self.profile["model"],self.latest.obs.features)
            if warning:
                QMessageBox.information(self,"Сменилось положение",warning)
                return
        if task in (PILOT,PRACTICE):
            from .pilot import Pilot
            if task==PRACTICE:
                from .directional import Practice
                profile = self.profile
                if self.net and self.use_net.isChecked():
                    profile = dict(profile,model=dict(profile["model"],_net=self.net))
                self.stage=Practice(self,profile,self.speed.value()/100,(0,.5,.8)[self.gesture.currentIndex()])
            else:
                self.stage=Pilot(self,self.profile)
            self.stage.setScreen(self.screen())
            self.stage.setGeometry(self.screen().geometry())
            self.stage.showFullScreen()
            return
        self.stage = Stage(
            self, CAL if task in (HEAD,FULL) else task, MODES.index(self.mode.currentText()), self.profile, self.smooth.isChecked()
        )
        if append:
            self.stage.before_append = self.profile["model"]
        if task in (HEAD,FULL):
            self.stage.aligning=True
            self.stage.full_head = task==FULL
            self.stage.turn_start = 19 if task==FULL else 5
            self.stage.targets=TRAIN+TARGETS[5:] if task==FULL else TARGETS
            self.stage.mode=0
        self.stage.setScreen(self.screen())
        self.stage.setGeometry(self.screen().geometry())
        self.stage.showFullScreen()

    def pilot_done(self,meta,rows):
        self.history.add(meta,rows)
        self.tabs.setCurrentWidget(self.history)
        success=[r["elapsed_s"] for r in rows if r["hit"]]
        text=f"Удержано целей: {len(success)} из {len(rows)}."
        if success:
            text+=f" Медиана времени до удержания: {np.median(success):.1f} с."
        for row in rows:
            if row["trial"] in (2,3) and "motion_frames" in row:
                counts = row["motion_frames"]
                label = "верхней" if row["trial"]==2 else "нижней"
                text += (f"\nНа {label} цели: движение вниз — {counts['down']} кадров из {counts['total']}, "
                         f"вверх — {counts['up']}, без прогноза — {counts['missing']}.")
        QMessageBox.information(self,PILOT,text+
            "\nИзмеряется положение виртуального указателя. Управление Windows осталось выключенным.")

    def completed(self, stage):
        try:
            self._finish(stage)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, OSError, cv2.error) as error:
            if self.stage is stage:
                stage.close()
            self.cursor_button.setEnabled(False)
            self.saved.setText("Серия прервана. Камеру можно использовать дальше.")
            QMessageBox.warning(self,"Не удалось завершить опыт",str(error))

    def _finish(self, stage):
        if stage.settings != self.key():
            raise RuntimeError("Настройки изменились. Прогон отменён.")
        duration = monotonic() - stage.started
        if stage.task==CAL and getattr(stage,"refining",False):
            from .personal import refine_edges
            refined = refine_edges(self.profile["model"],stage.groups)
            from .profile_check import validate
            updated = dict(self.profile,model=refined,stimulus=stage.style,
                           calibration_s=self.profile["calibration_s"]+duration)
            validate(updated,self.key())
            self.profile = updated
            self.undo_edges.show()
            self.saved.setText("Уточнение включено на этот сеанс.")
            self.use_net.setChecked(False)
            stage.start_check(self.profile)
            return
        if hasattr(stage,"public_base"):
            if stage.task == CAL:
                centers = np.array([np.median(g[:,:10],0) for g in stage.groups])
                head = transfer.adapt(stage.public_base,centers,stage.targets)
                stage.personal = False  # bypass personal controls and the Windows admission test
                stage.start_check(dict(model={"transfer":head},calibration_s=duration))
                return
            meta = dict(stage.settings,engine=transfer.LABEL,route="5 точек • MPIIFaceGaze",
                        protocol="Общая сеть • CC BY-NC-SA 4.0",scenario=stage.task,
                        calibration_s=stage.profile["calibration_s"],captured=stage.captured,
                        duration_s=len(stage.targets)*(stage.duration-stage.grace),
                        wall_s=duration,expected_trials=len(stage.targets),
                        valid_trials=len({r["trial"] for r in stage.rows if r["pred"] is not None}))
            self.history.add(meta,stage.rows)
            stats = summarize(meta,stage.rows)
            result = ("Нет пригодных прогнозов." if stats["median_px"] is None else
                      f"Медиана / P95: {stats['median_px']:.0f} / {stats['p95_px']:.0f} px.\n"
                      f"Попадания: {stats['hits']}/{stats['processed']} кадров. Потери: {stats['loss_rate']:.0%}.")
            QMessageBox.information(self,transfer.LABEL,result+"\nОсновной профиль не изменён.")
            return
        if stage.task == CAL:
            if stage.aligning:
                try:
                    if stage.full_head:
                        base = fit_personal(stage.groups[:19],TRAIN,self.gf.isChecked())
                        model = compensated(base,stage.groups[18:],full=True)
                        # Pose residuals belong to this session and must not silently
                        # carry over to another seating position on a later launch.
                        self.save_profile(dict(key=self.key(),model=base,calibration_s=duration))
                        self.train_net(stage.groups[:19],TRAIN)
                    else:
                        model = compensated(stage.profile["model"],stage.groups)
                except ValueError as e:
                    stage.close()
                    QMessageBox.information(self,HEAD,str(e))
                    return
                self.profile = dict(self.profile,model=model,alignment_s=duration,head_fit="full" if stage.full_head else "realign")
                stage.start_check(self.profile)
                return
            if stage.seated:
                model = seating.fit_seats(stage.groups, self.gf.isChecked())
            elif stage.personal:
                model = fit_personal(stage.groups,stage.targets,self.gf.isChecked())
            elif stage.motion:
                model = fit_paths(stage.groups)
            else:
                native = False
                if self.protocol.currentIndex() > 0:
                    native = {GF: "GF", BASE: True, "gazetrack": self.key()}[
                        self.engine.currentText()
                    ]
                model = train(stage.groups, stage.targets, native)
            profile = dict(key=self.key(), model=model, calibration_s=duration,
                           stimulus=stage.style)
            if hasattr(stage,"before_append"):
                from .personal import append_calibration
                profile = dict(self.profile,model=append_calibration(stage.before_append,model),
                               calibration_s=self.profile["calibration_s"]+duration,stimulus=stage.style)
            self.save_profile(profile)
            if stage.personal:
                self.train_net(stage.groups,stage.targets)
            self.saved.setText(
                f"Собрано: {len(stage.groups)} за {duration:.1f} с. Проверьте точность."
            )
            self.scenario.setCurrentIndex(0)
            if stage.personal:
                stage.start_check(profile)
            return
        cm = stage.cm
        meta = dict(
            stage.settings,
            scenario=stage.task,
            calibration_s=stage.profile["calibration_s"],
            cm=cm if all(cm) else None,
            captured=stage.captured,
            duration_s=len(stage.targets) * (stage.duration - stage.grace),
            wall_s=duration,
            expected_trials=len(stage.targets),
            valid_trials=len({r["trial"] for r in stage.rows if r["pred"] is not None}),
        )
        if "head" in stage.profile["model"]:
            meta["protocol"] += " + поправка yaw/pitch"
            meta["head_fit"] = stage.profile["head_fit"]
            meta["alignment_s"] = stage.profile["alignment_s"]
        if stage.task==ZOOM_TASK:
            details = zoom_reports(self.history,meta,stage)
            stage.close()
            QMessageBox.information(self,ZOOM_TASK,getattr(stage,"previous_results","")+details+
                                    "\nПропуски считаются промахами. Медиана — по полученным оценкам.")
            return
        if stage.task in (RELATIVE, HEAD_TEST):
            meta.update(paired_run=uuid4().hex, timing="shared_pipeline")
        if stage.task==RELATIVE:
            meta["anchor_s"] = stage.anchor_times
            lines = []
            for name,rows in {**stage.comparison,RELATIVE:stage.rows}.items():
                self.history.add(dict(meta,engine=name),rows)
                stats = summarize(meta,rows)
                if stats["median_px"] is None:
                    lines.append(name+": нет измерений")
                else:
                    lines.append(f"{name}: {stats['median_px']:.0f} px • попадания {stats['hit_rate']:.0%}")
            QMessageBox.information(self,RELATIVE,"\n".join(lines))
            return
        if stage.task==HEAD_TEST:
            meta["omit_angle"] = True
            meta["unconfirmed_turns"] = stage.unconfirmed
            meta["pose_verified"] = not stage.unconfirmed and verify(
                [r for r in stage.rows if r["pred"] is not None])
            if not meta["pose_verified"]:
                self.cursor_button.setEnabled(False)
                meta["scenario"] += " (повороты не подтверждены)"
            lines = [meta["scenario"]]
            for name,rows in {**stage.comparison,PERSONAL:stage.rows}.items():
                self.history.add(dict(meta,engine=name),rows)
                med = summarize(meta,rows)["median_px"]
                lines.append(f"{name}: {med:.0f} px" if med is not None else f"{name}: нет данных")
            if stage.aligning:
                self.cursor_button.setEnabled(
                    stage.pointer_eligible and meta["pose_verified"] and sys.platform=="win32")
                if self.cursor_button.isEnabled():
                    self.saved.setText("Порог пройден. Курсор включается вручную.")
                if not meta["pose_verified"]:
                    self.saved.setText("Курсор выключен: повороты не подтверждены.")
                    stage.previous_results = stage.previous_results.replace(
                        "Порог пройден. Курсор включается вручную.","Курсор выключен: повороты не подтверждены.")
                stage.previous_results += "\n".join(lines)+"\n\n"
                stage.start_zoom()
            else:
                QMessageBox.information(self,HEAD_TEST,"\n".join(lines))
            return
        if stage.keys:
            meta["selections"] = stage.selections
            meta["selection_accuracy"] = sum(
                v["selected"] == v["expected"] for v in stage.selections
            ) / len(stage.targets)
        if stage.task in SCENARIOS[6:]:
            poses = [
                [r["pose"] for r in stage.rows if r["trial"] == i and r["pose"]] for i in range(3)
            ]
            valid = False
            if min(map(len, poses)) >= 5:
                a, b, c = [np.median(p, axis=0) for p in poses]
                meta["pose_medians"] = [p.tolist() for p in (a, b, c)]
                if stage.task == SCENARIOS[6]:
                    valid = (
                        min(abs(b[0] - a[0]), abs(c[0] - a[0])) > 0.065
                        and (b[0] - a[0]) * (c[0] - a[0]) < 0
                    )
                else:
                    valid = b[-1] < 0.94 * a[-1] and c[-1] > 1.06 * a[-1]
            meta["pose_verified"] = bool(valid)
            if not valid:
                meta["scenario"] += " (изменение не подтверждено)"
            meta["omit_angle"] = True
        if stage.personal and stage.task==SCENARIOS[0]:
            self.tabs.setCurrentIndex(0)
            if "edge_map" in stage.profile["model"]:
                meta["protocol"] += " + уточнение краёв"
            meta["stimulus"] = stage.profile.get("stimulus",0)
            if stage.seated:
                meta["omit_angle"] = True
                meta["pose_verified"] = seating.verified(stage.rows)
            allowed,details = paired_reports(self.history,meta,stage)
            details += "\n"+self.net_info.text()
            if "edge_map" in stage.profile["model"]:
                details += "\nУточнение действует до смены профиля или выхода. Файл профиля не изменён."
                allowed = False  # perimeter check is diagnostic, not desktop authorization
            elif self.mode.currentText()==seating.ROUTE and not stage.seated:
                details += "\nСерия сохранена. Различий поз недостаточно для отдельной поправки."
            if stage.seated:
                details += "\n" + seating.report(stage.comparison.get("Мой взгляд · фильтр",[]),meta["screen"])
                allowed = allowed and meta["pose_verified"]
            stage.pointer_eligible = allowed
            needs_pose = "head" in stage.profile["model"]
            self.cursor_button.setEnabled(allowed and not needs_pose and sys.platform=="win32")
            summary = "Порог пройден. Курсор включается вручную." if allowed else "Курсор выключен: недостаточная точность или полнота."
            if "edge_map" in stage.profile["model"]:
                summary = "Уточнение активно. Проверка краёв не включает прямое наведение Windows."
            self.saved.setText(summary)
            if stage.aligning:
                if allowed:
                    self.saved.setText("Курсор выключен до подтверждения поворотов.")
                stage.previous_results = "Медиана / P95   •   попадания\n"+details+"\n"+summary+"\n\n"
                stage.start_head_test()
                return
            if needs_pose and allowed:
                summary="Для режима с поворотами нужна полная серия с проверкой позы."
                self.saved.setText(summary)
            QMessageBox.information(self,"Сравнение на одних кадрах",
                "Медиана / P95   •   меньше лучше\n\n"+details+"\n\n"+summary+
                "\nПопадание — кадр в зоне ±5,5% ширины и ±7,5% высоты."
                "\nОшибка считается по кадрам с прогнозом. Скачок — между кадрами одной цели.")
            return
        self.history.add(meta, stage.rows)
        self.tabs.setCurrentWidget(self.history)
        self.saved.setText(f"Целей с прогнозом: {meta['valid_trials']}/{len(stage.targets)}")

    def save_profile(self,profile):
        from .profile_check import validate
        validate(profile,self.key())
        path = self.path()
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(profile, allow_nan=False), encoding="utf-8")
        if path.exists():
            import shutil
            shutil.copyfile(path,path.with_suffix(".previous.json"))
        tmp.replace(path)
        self.load()

    def closeEvent(self, event):
        self.closing = True
        self.disarm()
        if self.stage:
            self.stage.close()
        if self.worker:
            self.worker.request_stop()
            self.worker.join(2)
        super().closeEvent(event)


STYLE = """
QWidget {background:#08121f; color:#e7f2fc; font: 10pt "Segoe UI";}
QLabel {background:transparent;}
QLabel#title {font-size:21px; font-weight:700; color:#65f5bf;}
QLabel#heading {font-size:18px; font-weight:600; padding:6px 0;}
QLabel#preview, QLabel#status {background:#102438; color:#abd4ef; border-radius:9px; padding:10px;}
QScrollArea, QTabWidget::pane {border:0;}
QTabBar::tab {padding:10px 15px; color:#a0bdd3; border-bottom:2px solid #21374e;}
QTabBar::tab:selected {color:#65f5bf; border-bottom-color:#65f5bf;}
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {
  padding:7px; background:#142a40; border:1px solid #33516b; border-radius:6px;}
QPushButton:hover, QComboBox:hover {background:#204362; border-color:#77caff;}
QPushButton:pressed {background:#175453;}
QPushButton#primary {background:#65f5bf; color:#081c24; font-weight:600; padding:9px;}
QPushButton#primary:hover {background:#92ffdb;}
QPushButton:disabled, QPushButton#primary:disabled, QComboBox:disabled, QSpinBox:disabled {color:#8297ac; background:#0f1b29;}
QAbstractItemView {selection-background-color:#175453; selection-color:white;}
QHeaderView::section {background:#14263c; padding:5px;}
QToolTip {color:white;background:#14263c;}
"""

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    lab = Lab()
    primary = app.primaryScreen()
    lab.setScreen(primary)
    lab.resize(lab.size().boundedTo(primary.availableGeometry().size()*.93))
    lab.move(primary.availableGeometry().center()-lab.rect().center())
    lab.restore_setup()
    app.aboutToQuit.connect(lab.remember_setup)
    lab.show()
    lab.windowHandle().screenChanged.connect(lab.load)
    lab.load()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
