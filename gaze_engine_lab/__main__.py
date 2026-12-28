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
    QMessageBox,
)

from .camera import HOME
from .runtime import BASE, OV, GF, Worker
from .stage import Stage, SCENARIOS, MODES, LIVE, CAL
from .calibration import train, fit_paths, predict
from .personal import PERSONAL, fit_personal,TRAIN
from .evidence import paired_reports, zoom_reports
from .head import HEAD, FULL, HEAD_TEST, TARGETS, compensated, verify,mismatch
from .precision import ZOOM_TASK, RELATIVE
from .metrics import summarize
from .pointer import Pointer
from .fixfilter import GazeFilter
from .history import History

PILOT="Указатель по направлению"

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
        self.setWindowTitle("AAAMoiGlaza  /  Мой взгляд • управление по направлению")
        self.resize(1060, 690)
        main = QVBoxLayout(self)
        top = QHBoxLayout()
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
        options.addWidget(self.cursor_button)
        main.addLayout(options)
        self.description = QLabel()
        self.description.setWordWrap(True)
        main.addWidget(self.description)
        self.status = QLabel(
            "Выберите движок и включите камеру. Обработка локальная, без записи видео."
        )
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        main.addWidget(self.status)
        self.tabs = QTabWidget()
        main.addWidget(self.tabs)
        setup = QWidget()
        self.tabs.addTab(setup, "Камера и калибровка")
        row = QHBoxLayout(setup)
        left = QVBoxLayout()
        row.addLayout(left, 1)
        self.image = QLabel("Предпросмотр")
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left.addWidget(self.image, 1)
        eyes = QHBoxLayout()
        self.eyes = [QLabel(), QLabel()]
        for label in self.eyes:
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            eyes.addWidget(label)
        left.addLayout(eyes)
        self.stats = QLabel()
        self.stats.setMinimumHeight(98)
        left.addWidget(self.stats)
        form = QFormLayout()
        row.addLayout(form, 1)
        self.protocol = combo([])
        self.mode = combo(MODES[:4])
        self.saved = QLabel()
        self.saved.setWordWrap(True)
        form.addRow("Протокол", self.protocol)
        form.addRow("Маршрут", self.mode)
        self.calibrate = button("Начать калибровку", lambda: self.begin(CAL))
        form.addRow(self.calibrate)
        self.realign = button("Повторная привязка • прежняя посадка",lambda:self.begin(HEAD))
        self.full_head = button("24 фиксации • с поворотами и ×5",lambda:self.begin(FULL))
        self.relative = button("От центра к цели • 40 секунд",lambda:self.begin(RELATIVE))
        self.pilot_button=button("Указатель по направлению • 6 целей",lambda:self.begin(PILOT))
        left.addWidget(self.relative)
        left.addWidget(self.pilot_button)
        form.addRow(self.full_head)
        form.addRow(self.realign)
        form.addRow(self.saved)
        self.smooth = QCheckBox("Показывать также сглаженную точку")
        self.smooth.setChecked(True)
        form.addRow(self.smooth)
        form.addRow(button(LIVE, lambda: self.begin(LIVE)))
        form.addRow(QLabel("Для см и градусов заполните все три поля:"))
        self.physical = []
        for name in ("Ширина экрана", "Высота экрана", "До глаз"):
            field = QDoubleSpinBox()
            field.setRange(0, 500)
            field.setSuffix(" см")
            field.setSpecialValueText("не задано")
            self.physical.append(field)
            form.addRow(name, field)
        self.scenario = combo(SCENARIOS)
        form.addRow("Опыт", self.scenario)
        form.addRow(button("Запустить измерение", lambda: self.begin(self.scenario.currentText())))
        form.addRow(QLabel("Esc — выход из опыта. Пробел — повтор при обучении."))
        self.history = History()
        self.tabs.addTab(self.history, "Исследования и экспорт")
        self.engine.currentIndexChanged.connect(self.configure)
        for control in (self.protocol, self.mode, self.device):
            control.currentIndexChanged.connect(self.load)
        self.camera.valueChanged.connect(self.load)
        self.gf.toggled.connect(self.load)
        self.hd.toggled.connect(self.load)
        self.configure()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(16)

    def configure(self):
        name = self.engine.currentText()
        personal = name==PERSONAL
        for w in (self.hd,self.gf,self.cursor_button,self.realign,self.full_head,self.relative,self.pilot_button):
            w.setVisible(personal)
        self.scenario.clear()
        self.scenario.addItems(SCENARIOS+([RELATIVE,HEAD_TEST,ZOOM_TASK] if personal else []))
        self.hd.setChecked(personal)
        self.mode.clear()
        self.mode.addItems([MODES[4],*MODES[:3]] if personal else MODES[:4])
        self.calibrate.setText("Калибровка + проверка  •  около минуты" if personal else "Начать калибровку")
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

    def load(self):
        self.disarm()
        self.cursor_button.setEnabled(False)
        self.profile = None
        try:
            path = self.path()
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                from .profile_check import validate
                validate(data,self.key())
                self.profile = data
        except (OSError, ValueError, TypeError, KeyError):
            self.saved.setText("Ошибка профиля. Повторите калибровку.")
            return
        self.saved.setText(
            "Профиль загружен. Проверьте на новых целях."
            if self.profile
            else "Для выбранных настроек нужна калибровка."
        )

    def switch(self):
        self.disarm()
        self.cursor_button.setEnabled(False)
        if self.worker:
            self.worker.done.set()
            self.toggle.setEnabled(False)
            self.status.setText("Освобождаем камеру…")
            return
        self.worker = Worker(
            self.camera.value(), self.engine.currentText(), self.device.currentText(),
            self.gf.isChecked(),self.hd.isChecked()
        )
        self.worker.start()
        self.status.setText("Загрузка модели и подключение камеры…")
        self.toggle.setText("Остановить / сменить движок")
        for w in (self.camera, self.engine, self.device,self.gf,self.hd):
            w.setEnabled(False)

    def disarm(self):
        if self.pointer:
            self.pointer.stop()
            self.pointer = None
        self.cursor_button.setText("Курсор Windows • без кликов")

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
                if self.stage:
                    self.stage.close()
                self.status.setText(worker.error or "Камера остановлена")
                if not worker.is_alive():
                    self.worker = self.latest = None
                    for w in (self.camera, self.engine, self.device, self.toggle,self.hd,self.gf):
                        w.setEnabled(True)
                    self.toggle.setText("Включить камеру")
                    for label in (self.stats, self.image, *self.eyes):
                        label.clear()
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
                    if self.pointer:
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
            worker.done.set()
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
                    self.status.setText(warning+" Или начните заново: «24 фиксации».")

    def begin(self, task):
        if self.stage:
            return
        if task==FULL:
            self.mode.setCurrentIndex(0)
        if self.engine.currentText()!=PERSONAL or task==CAL or not self.profile or self.key()!=self.profile.get("key"):
            self.load()
        self.disarm()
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
        if task in (HEAD,LIVE,ZOOM_TASK) and self.engine.currentText()==PERSONAL:
            warning=mismatch(self.profile["model"],self.latest.obs.features)
            if warning:
                QMessageBox.information(self,"Сменилось положение",warning+"\nДля новой посадки выберите «24 фиксации».")
                return
        if task==PILOT:
            from .pilot import Pilot
            self.stage=Pilot(self,self.profile)
            self.stage.setScreen(self.screen())
            self.stage.setGeometry(self.screen().geometry())
            self.stage.showFullScreen()
            return
        self.stage = Stage(
            self, CAL if task in (HEAD,FULL) else task, MODES.index(self.mode.currentText()), self.profile, self.smooth.isChecked()
        )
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
        if stage.task == CAL:
            if stage.aligning:
                try:
                    if stage.full_head:
                        base = fit_personal(stage.groups[:19],TRAIN,self.gf.isChecked())
                        model = compensated(base,stage.groups[18:],full=True)
                        # Pose residuals belong to this session and must not silently
                        # carry over to another seating position on a later launch.
                        self.save_profile(dict(key=self.key(),model=base,calibration_s=duration))
                    else:
                        model = compensated(stage.profile["model"],stage.groups)
                except ValueError as e:
                    stage.close()
                    QMessageBox.information(self,HEAD,str(e))
                    return
                self.profile = dict(self.profile,model=model,alignment_s=duration,head_fit="full" if stage.full_head else "realign")
                stage.start_check(self.profile)
                return
            if stage.personal:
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
            profile = dict(key=self.key(), model=model, calibration_s=duration)
            self.save_profile(profile)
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
            allowed,details = paired_reports(self.history,meta,stage)
            stage.pointer_eligible = allowed
            needs_pose = "head" in stage.profile["model"]
            self.cursor_button.setEnabled(allowed and not needs_pose and sys.platform=="win32")
            summary = "Порог пройден. Курсор включается вручную." if allowed else "Курсор выключен: недостаточная точность или полнота."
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
                "\nВсе строки включают время общего анализа.")
            return
        self.history.add(meta, stage.rows)
        self.tabs.setCurrentWidget(self.history)
        self.saved.setText(f"Целей с прогнозом: {meta['valid_trials']}/{len(stage.targets)}")

    def save_profile(self,profile):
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
        self.disarm()
        if self.stage:
            self.stage.close()
        if self.worker:
            self.worker.done.set()
            self.worker.join(2)
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(
        "QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {padding: 5px;} "
        "QTabBar::tab {padding: 9px 18px;} QLabel {font-size: 13px;}"
    )
    lab = Lab()
    primary = app.primaryScreen()
    lab.setScreen(primary)
    lab.move(primary.availableGeometry().center()-lab.rect().center())
    lab.engine.setCurrentText(PERSONAL)
    lab.show()
    lab.load()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
