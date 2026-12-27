"""Published gaze input approaches and comparable trials on the local keyboard."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import median

from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QPushButton, QSpinBox, QTabWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from .benchmark import PHRASES
from .research_plots import ComparisonPlot


COMPARISON_PHRASES = tuple(phrase.casefold() for phrase in PHRASES)
MARKET_REPORT = (
    "https://github.com/Ditanik/AAAMoiGlaza/blob/"
    "05d765d9e0538d701f29fe93cf540647eabdc53d/docs/gaze-keyboard-research.md"
)

METHODS = {
    "direct": (
        "По удержанию",
        "Посмотри на клавишу и дождись заполнения индикатора. Метод подходит, когда "
        "взгляд стабильно попадает в отдельные клавиши. Короткая задержка повышает риск случайного выбора.",
    ),
    "grouped": (
        "По группам",
        "Удержи взгляд на большой группе, затем на букве. Цели крупнее, а на каждый "
        "символ требуется два выбора. Подходит, когда трудно удержаться на маленькой клавише.",
    ),
    "gesture": (
        "Морганием",
        "Зафиксируй букву, медленно моргни и снова посмотри на ту же клавишу. "
        "Короткое моргание и переход на другую цель отменяют подтверждение. "
        "Выдержка ниже действует на служебные кнопки, которые подтверждаются удержанием.",
    ),
}

MAPPERS = {
    "linear": ("Линейная", "Оценивает точку по линейной связи между признаками и координатами экрана."),
    "ridge": ("Ridge", "Подбирает регуляризованное отображение с признаками глаза и позы головы."),
    "rbf": ("RBF", "Добавляет локальные поправки вокруг калибровочных точек с плавным спадом влияния."),
    "idw": ("IDW", "Оценивает положение по соседним калибровочным точкам в пространстве признаков."),
    "pose": ("С учётом позы", "Аффинное отображение с явными углами и сдвигом головы. "
             "При обучении учитывается разброс прогнозов внутри фиксации."),
}

GAZE_SOURCES = {
    "MediaPipe и OpenCV": (
        "Интегрировано · автоматические тесты · обработка записанного видео",
        "Face Landmarker на CPU выделяет ориентиры лица и радужки и оценивает позу. "
        "OpenCV обрабатывает кадр. Приложение проверяет яркость и контраст каждого глаза. "
        "Блики, очки и тени могут снизить качество. Сегментация зрачка и solvePnP изучены отдельно. "
        "Координаты экрана здесь дают персональные модели. Библиотеки Apache 2.0.",
        (("Face Landmarker", "https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker"),
         ("OpenCV solvePnP", "https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html")),
    ),
    "Персональные модели": (
        "Интегрировано · автоматические тесты · живая точность текущей версии требует проверки",
        "Линейная модель проста. Ridge регуляризует коэффициенты. RBF добавляет локальные "
        "поправки, IDW интерполирует по соседям, модель с позой использует углы, сдвиг и масштаб лица. "
        "Все работают локально на CPU. Ridge включает полиномиальные признаки. "
        "SVR изучен как альтернатива. Методы сравнивались на сохранённых медианах одного сеанса.",
        (("Персонализация взгляда · ICCV 2019", "https://openaccess.thecvf.com/content_ICCV_2019/papers/Park_Few-Shot_Adaptive_Gaze_Estimation_ICCV_2019_paper.pdf"),
         ("One Euro · CHI 2012", "https://gery.casiez.net/publications/CHI2012-casiez.pdf"),
         ("Ridge", "https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression-and-classification"),
         ("SVR", "https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html")),
    ),
    "OpenVINO ADAS": (
        "Исследовано · инференс проверен на записи · в рабочий трекинг не интегрировано",
        "Сеть принимает два кропа глаз 60 × 60 и позу головы, возвращает 3D-направление. "
        "Официальные FP32 и FP16-INT8 веса проверялись на CPU. Для координат экрана "
        "понадобится персональная калибровка. Apache 2.0 распространяется на веса по ответу проекта.",
        (("Модель", "https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/gaze-estimation-adas-0002/README.md"),
         ("Лицензия весов", "https://github.com/openvinotoolkit/open_model_zoo/issues/4060")),
    ),
    "L2CS-Net": (
        "Изучено · не интегрировано · CPU не измерялся",
        "ResNet-50 оценивает углы по лицу. Опубликован запуск PyTorch на CPU с загруженными весами. "
        "Код MIT. Условия распространения контрольной точки уточняются отдельно. "
        "Для экранной точки понадобятся геометрия установки или персональное отображение углов.",
        (("Код и веса", "https://github.com/Ahmednull/L2CS-Net"),
         ("Лицензия кода", "https://github.com/Ahmednull/L2CS-Net/blob/main/LICENSE")),
    ),
    "ETH-XGaze и ptgaze": (
        "Изучено · не интегрировано · CPU не измерялся",
        "ETH-XGaze публикует код базовой модели, веса и крупный датасет с разными позами головы. "
        "Код базовой модели CC BY-NC-SA 4.0, доступ к датасету по соглашению. "
        "Демонстрация ptgaze запускает локальный PyTorch с опубликованными весами; "
        "MIT относится к коду демонстрации. Направление требует привязки к экрану.",
        (("ETH-XGaze", "https://github.com/xucong-zhang/ETH-XGaze"),
         ("ptgaze", "https://github.com/hysts/pytorch_mpiigaze_demo"),
         ("Условия весов ptgaze", "https://github.com/hysts/pytorch_mpiigaze_demo/issues/22")),
    ),
    "Gaze360": (
        "Изучено · не интегрировано · CPU не измерялся",
        "Временная модель по последовательности кадров оценивает 3D-вектор для разных поз. "
        "Доступны код и демонстрации; код и данные предназначены для некоммерческих исследований. "
        "Угловая ошибка исследования и экранная ошибка приложения измеряют разные величины.",
        (("Код и статья", "https://github.com/erkil1452/gaze360"),),
    ),
    "WebGazer": (
        "Изучено · отдельный веб-проект · не интегрировано в настольное приложение",
        "Браузерная регрессия привязывает признаки глаз к координатам страницы, обучаясь на действиях "
        "пользователя. Работает локально при наличии зависимостей браузера. "
        "В package.json указана GPL-3.0-or-later.",
        (("Код", "https://github.com/brownhci/WebGazer"),
         ("Лицензия пакета", "https://github.com/brownhci/WebGazer/blob/master/package.json")),
    ),
}
POSE_NAMES = {"normal": "Обычная", "head_shift": "Сдвиг головы", "all": "Все"}

MARKET = {
    "ИК-трекеры и Windows Eye Control": (
        "Аппаратная оценка взгляда и выбор удержанием",
        "В обзоре Tobii Dynavox и Eyegaze Edge выделены как примеры ИК-трекеров, "
        "которые оценивают взгляд по зрачку и блику роговицы. Windows Eye Control "
        "получает координаты от совместимого трекера. В обзоре отмечены отдельные "
        "выдержки для печати и навигации и набор проведением взгляда по буквам.",
        (("Tobii Dynavox", "https://us.tobiidynavox.com/pages/pceye"),
         ("Microsoft Eye Control", "https://support.microsoft.com/en-us/accessibility/windows/eye-control/eye-control-basics-in-windows")),
    ),
    "WebGazer и EyeGestures": (
        "Веб-камера, калибровка и экранные координаты",
        "WebGazer в обзоре сопоставлялся с регрессией по признакам глаз и калибровкой "
        "кликами. EyeGestures служил примером калибровки по движущейся цели. "
        "В АААМоиГлаза этот класс представлен собственными моделями на общих признаках камеры.",
        (("WebGazer", "https://github.com/brownhci/WebGazer"),
         ("EyeGestures", "https://github.com/NativeSensors/EyeGestures")),
    ),
    "OptiKey": (
        "Фиксация клавиши и подтверждение удержанием",
        "Сначала взгляд закрепляет цель, затем удержание завершает выбор. "
        "Обзор отмечает сохранение незавершённой фиксации на короткое время при уходе взгляда. "
        "В АААМоиГлаза устойчивое удержание и блокировка повторного выбора реализованы в текущей клавиатуре.",
        (("OptiKey", "https://github.com/OptiKey/OptiKey"),),
    ),
    "GazeTracking и направленные клавиатуры": (
        "Выбор по направлению и более крупные области",
        "Дискретные направления подходят для движения по меню или кольцу букв. "
        "В обзоре приведены GazeTracking, Hex-o-Spell и GazeWheel. «По группам» "
        "в АААМоиГлаза тоже увеличивает первую цель, используя экранные координаты и удержание.",
        (("GazeTracking", "https://github.com/antoinelame/GazeTracking"),
         ("Hex-o-Spell", "https://github.com/nilseuropa/hex-o-spell"),
         ("GazeWheel", "https://gazewheel.org/")),
    ),
    "Dasher": (
        "Наведение и масштабирование текста",
        "В Дашере взгляд направляет курсор, а языковая модель определяет размер областей "
        "букв. Для такого ввода нужна плавная наводка.",
        (("Dasher", "https://www.inference.org.uk/dasher/DasherSummary.html"),),
    ),
    "Сканирование и переключатели": (
        "Последовательная подсветка и отдельное подтверждение",
        "В обзоре строки и столбцы подсвечиваются по очереди, а пользователь подтверждает "
        "выбор переключателем или морганием. В АААМоиГлаза режим «Морганием» подтверждает "
        "клавишу, на которой уже зафиксирован взгляд.",
        (("Обзор подходов к вводу взглядом", "https://dl.acm.org/doi/10.1145/3655596"),),
    ),
}


def _label(text, style="description"):
    result = QLabel(text)
    if style:
        result.setObjectName(style)
    result.setWordWrap(True)
    return result


def _card():
    frame = QFrame(objectName="card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(15, 13, 15, 13)
    layout.setSpacing(9)
    return frame, layout


def _button(text, primary=False):
    button = QPushButton(text)
    if primary:
        button.setObjectName("primary")
    return button


def _table(headers):
    table = QTableWidget(0, len(headers))
    table.setObjectName("researchTable")
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.setWordWrap(False)
    table.setShowGrid(False)
    table.setAlternatingRowColors(True)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(27)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    table.setMinimumHeight(174)
    return table


def _put_rows(table, rows):
    table.setRowCount(len(rows))
    for row_index, row in enumerate(rows):
        for column, value in enumerate(row):
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            table.setItem(row_index, column, item)


def _numeric(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _format(value, decimal=1, suffix=""):
    value = _numeric(value)
    return f"{value:.{decimal}f}{suffix}" if value is not None else "—"


def _percent(value):
    value = _numeric(value)
    return _format(value * 100 if value is not None else None, 1, "%")


def _p90(summary):
    if (p90 := _numeric(summary.get("p90_px"))) is not None:
        return p90
    errors = sorted(value for raw in summary.get("errors_px", ()) if (value := _numeric(raw)) is not None)
    if not errors:
        return None
    idx = .9 * (len(errors) - 1)
    lower = int(idx)
    fraction = idx - lower
    return errors[lower] + fraction * (errors[min(lower + 1, len(errors) - 1)] - errors[lower])


@dataclass(frozen=True)
class TrialEntry:
    method: str
    phrase: str
    dwell_ms: int | None
    model: str
    cohort: str
    fps: float | None
    seconds: float | None
    words_per_minute: float | None
    error_rate: float | None
    corrections: float | None
    letter_hits: float | None
    sources: tuple[str, ...]

    @classmethod
    def from_report(cls, report):
        phrase = str(report.get("phrase") or report.get("reference") or "").casefold()
        phrase = phrase if phrase in COMPARISON_PHRASES else ""
        method = report.get("method")
        raw_sources = report.get("input_sources") or ()
        if isinstance(raw_sources, str):
            raw_sources = (raw_sources,)
        accepted = {"gaze", "physical_keyboard", "mouse", "manual"}
        sources = tuple(sorted({source if isinstance(source, str) and source in accepted else "unknown"
                                for source in raw_sources}))
        dwell_ms = _numeric(report.get("dwell_ms"))
        raw_fps = report.get("camera_fps", report.get("fps"))
        return cls(
            method=method if method in METHODS else "",
            phrase=phrase, dwell_ms=int(dwell_ms) if dwell_ms else None,
            model=str(report.get("model_label") or report.get("algorithm") or ""),
            cohort=str(report.get("cohort") or report.get("profile_revision") or ""),
            fps=_numeric(raw_fps), seconds=_numeric(report.get("seconds")),
            words_per_minute=_numeric(report.get("wpm_5_chars")), error_rate=_numeric(report.get("cer")),
            corrections=_numeric(report.get("corrections")), letter_hits=_numeric(report.get("letter_action_hit_rate")),
            sources=sources,
        )

    @property
    def camera_only(self):
        return self.sources == ("gaze",)

    @property
    def source_label(self):
        if self.camera_only:
            return "Взгляд"
        if "gaze" in self.sources:
            return "Смешанный"
        if self.sources:
            return "Ручной"
        return "Не указан"

    def comparable_to(self, other):
        if not (self.camera_only and other.camera_only and self.cohort and self.phrase
                and self.dwell_ms and self.model and self.fps and other.fps):
            return False
        conditions = (self.cohort, self.phrase, self.dwell_ms, self.model)
        if conditions != (other.cohort, other.phrase, other.dwell_ms, other.model):
            return False
        return abs(self.fps - other.fps) <= max(2., .20 * min(self.fps, other.fps))


class ResearchPanel(QWidget):
    method_changed = pyqtSignal(str)
    dwell_changed = pyqtSignal(int)
    try_requested = pyqtSignal(str, int)
    trial_requested = pyqtSignal(str, str, int)
    accuracy_requested = pyqtSignal()
    algorithm_changed = pyqtSignal(str)
    calibration_requested = pyqtSignal()
    live_point_requested = pyqtSignal()

    @property
    def compare_requested(self):
        return self.accuracy_requested

    def __init__(self, parent=None, *, dwell_ms=650):
        super().__init__(parent)
        self.trials = []
        self.comparisons = {}
        self.accuracy_history = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("researchTabs")
        self.tabs.tabBar().setObjectName("researchTabBar")
        self.tabs.setDocumentMode(True)
        layout.addWidget(self.tabs)
        self.tabs.addTab(self._build_methods(dwell_ms), "Способы ввода")
        self.tabs.addTab(self._build_market(), "Обзор рынка")
        self.tabs.addTab(self._build_trials(), "Набор фразы")
        self.tabs.addTab(self._build_comparisons(), "Точность моделей")
        self.tabs.addTab(self._build_gaze_sources(), "Алгоритмы и источники")
        self.set_active("direct", dwell_ms)
        self.set_availability(False, False)
        self.set_gaze_active("ridge")
        self.set_gaze_availability(can_calibrate=False, can_show_live=False, can_check=False)

    def _build_methods(self, dwell_ms):
        page, layout = _card()
        self.method = QComboBox()
        self.method.setAccessibleName("Способ ввода")
        for key, (title, _) in METHODS.items():
            self.method.addItem(title, key)
        self.dwell = QSpinBox()
        self.dwell.setAccessibleName("Задержка удержания")
        self.dwell.setRange(350, 1800)
        self.dwell.setSingleStep(50)
        self.dwell.setSuffix(" мс")
        self.dwell.setValue(dwell_ms)
        controls = QGridLayout()
        method_label = QLabel("Способ")
        method_label.setBuddy(self.method)
        dwell_label = QLabel("Задержка удержания")
        dwell_label.setBuddy(self.dwell)
        controls.addWidget(method_label, 0, 0)
        controls.addWidget(self.method, 0, 1)
        controls.addWidget(dwell_label, 1, 0)
        controls.addWidget(self.dwell, 1, 1)
        controls.setColumnStretch(1, 1)
        layout.addLayout(controls)
        self.method_description = _label("")
        layout.addWidget(self.method_description)
        self.active_model = _label("", "small")
        layout.addWidget(self.active_model)
        self.phrase = QComboBox()
        self.phrase.setAccessibleName("Фраза для сравнения")
        for phrase in PHRASES:
            self.phrase.addItem(phrase, phrase)
        phrase_label = QLabel("Фраза для сравнения")
        phrase_label.setBuddy(self.phrase)
        layout.addWidget(phrase_label)
        layout.addWidget(self.phrase)
        actions = QHBoxLayout()
        self.try_button = _button("Попробовать")
        self.trial_button = _button("Замерить набор", primary=True)
        actions.addWidget(self.try_button)
        actions.addWidget(self.trial_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        self.availability = _label("", "small")
        layout.addWidget(self.availability)
        layout.addStretch(1)
        self.method.currentIndexChanged.connect(self._selection_changed)
        self.dwell.valueChanged.connect(self.dwell_changed)
        self.try_button.clicked.connect(self._request_try)
        self.trial_button.clicked.connect(self._request_trial)
        return page

    def _build_market(self):
        page, layout = _card()
        layout.addWidget(_label(
            "В обзоре от 7–8 декабря 2026 года отдельно сравнивались оценка направления или точки взгляда "
            "и подтверждение выбора. Выбери подход, чтобы посмотреть его применение."
        ))
        self.market = QComboBox()
        self.market.setAccessibleName("Подход из обзора рынка")
        self.market.addItems(MARKET)
        layout.addWidget(self.market)
        self.market_title = _label("", "sectionTitle")
        self.market_text = _label("")
        self.market_sources = _label("", "small")
        self.market_sources.setOpenExternalLinks(True)
        self.market_sources.setTextFormat(Qt.TextFormat.RichText)
        for item in (self.market_title, self.market_text, self.market_sources):
            layout.addWidget(item)
        report_link = _label(f'<a href="{MARKET_REPORT}">Открыть исходный обзор ветки analytics/gaze-keyboard-market</a>', "small")
        report_link.setOpenExternalLinks(True)
        layout.addWidget(report_link)
        layout.addStretch(1)
        self.market.currentTextChanged.connect(self._show_market)
        self._show_market(self.market.currentText())
        return page

    def _build_trials(self):
        page, layout = _card()
        self.trial_summary = _label("Здесь появятся завершённые замеры фраз.")
        layout.addWidget(self.trial_summary)
        self.trial_phrase = QComboBox()
        self.trial_phrase.setAccessibleName("Фраза в журнале замеров")
        for phrase in PHRASES:
            self.trial_phrase.addItem(phrase, phrase.casefold())
        self.trial_phrase.addItem("Фраза не указана", "")
        self.trial_phrase.currentIndexChanged.connect(self._render_trials)
        layout.addWidget(self.trial_phrase)
        self.trial_table = _table(("Способ", "Слов/мин", "CER", "Испр.", "Буквы", "Кадр/с", "Ввод"))
        layout.addWidget(self.trial_table)
        layout.addWidget(_label(
            "Сравнивай прогоны с одной фразой, той же моделью и задержкой удержания. "
            "Слово — пять символов. CER — доля правок, необходимых для совпадения с фразой. "
            "«Буквы» — совпадения отдельных нажатий с ожидаемой буквой.",
            "small",
        ))
        layout.addStretch(1)
        return page

    def _build_gaze_sources(self):
        page, layout = _card()
        self.gaze_source = QComboBox()
        self.gaze_source.setAccessibleName("Метод из исследования")
        self.gaze_source.addItems(GAZE_SOURCES)
        self.gaze_source_status = _label("", "sectionTitle")
        self.gaze_source_text = _label("")
        self.gaze_source_links = _label("", "small")
        self.gaze_source_links.setOpenExternalLinks(True)
        for item in (self.gaze_source, self.gaze_source_status, self.gaze_source_text, self.gaze_source_links):
            layout.addWidget(item)
        layout.addStretch(1)
        self.gaze_source.currentTextChanged.connect(self._show_gaze_source)
        self._show_gaze_source(self.gaze_source.currentText())
        return page

    def _show_gaze_source(self, topic):
        status, description, links = GAZE_SOURCES[topic]
        self.gaze_source_status.setText(status)
        self.gaze_source_text.setText(description)
        self.gaze_source_links.setText(" · ".join(f'<a href="{url}">{name}</a>' for name, url in links))

    def _build_comparisons(self):
        page, layout = _card()
        self.mapper = QComboBox()
        self.mapper.setAccessibleName("Алгоритм отслеживания взгляда")
        for method, (title, _) in MAPPERS.items():
            self.mapper.addItem(title, method)
        mapper_label = QLabel("Алгоритм отслеживания")
        mapper_label.setBuddy(self.mapper)
        layout.addWidget(mapper_label)
        layout.addWidget(self.mapper)
        self.mapper_description = _label("")
        layout.addWidget(self.mapper_description)
        actions = QHBoxLayout()
        self.calibration_button = _button("Калибровать")
        self.live_point_button = _button("Показать точку")
        self.compare_button = _button("Проверить взгляд", primary=True)
        actions.addWidget(self.calibration_button)
        actions.addWidget(self.live_point_button)
        actions.addWidget(self.compare_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        sources = QHBoxLayout()
        self.comparison_source = QComboBox()
        self.comparison_source.setAccessibleName("Источник сравнения моделей")
        self.comparison_source.addItem("Камера · фиксации", "camera")
        self.comparison_source.addItem("Камера · движение", "moving")
        self.comparison_source.addItem("Синтетический пример", "synthetic")
        self.comparison_source.addItem("Запись · локальный файл", "fixture")
        sources.addWidget(self.comparison_source, 1)
        self.import_button = _button("Открыть отчёт")
        self.export_button = _button("Сохранить JSON")
        sources.addWidget(self.import_button)
        sources.addWidget(self.export_button)
        layout.addLayout(sources)
        self.comparison_summary = _label("")
        self.comparison_summary.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.comparison_summary)
        self.result_tabs = QTabWidget()
        self.comparison_table = _table(("Модель", "Поза", "Средняя, px", "Медиана, px", "P90, px", "В цели",
                                        "Точки", "RMSE, px", "P95, px", "От диаг.", "Дрожание, px",
                                        "Прогноз P95, мс", "Обучение, мс"))
        self.result_tabs.addTab(self.comparison_table, "Таблица")
        plot_page = QWidget()
        plot_layout = QVBoxLayout(plot_page)
        controls = QHBoxLayout()
        self.plot_mode = QComboBox()
        self.plot_mode.setAccessibleName("Вид графика")
        self.plot_mode.addItem("Ошибки фиксаций", "errors")
        self.plot_mode.addItem("Карта экрана", "map")
        self.plot_mode.addItem("Задержка и точность", "speed")
        self.plot_model = QComboBox()
        self.plot_model.setAccessibleName("Модель для графика")
        self.plot_pose = QComboBox()
        self.plot_pose.setAccessibleName("Поза для графика")
        for control in (self.plot_mode, self.plot_model, self.plot_pose):
            controls.addWidget(control)
            control.currentIndexChanged.connect(self._render_plot)
        plot_layout.addLayout(controls)
        self.plot = ComparisonPlot()
        plot_layout.addWidget(self.plot, 1)
        self.result_tabs.addTab(plot_page, "Графики")
        self.comparison_details = _label("", "small")
        self.comparison_details.setTextFormat(Qt.TextFormat.PlainText)
        self.comparison_details.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        details_page = QWidget()
        details_layout = QVBoxLayout(details_page)
        details_layout.addWidget(self.comparison_details)
        self.result_tabs.addTab(details_page, "Условия")
        layout.addWidget(self.result_tabs, 1)
        self.repeatability_summary = _label("", "small")
        layout.addWidget(self.repeatability_summary)
        self.mapper.currentIndexChanged.connect(self._change_algorithm)
        self.calibration_button.clicked.connect(self.calibration_requested)
        self.live_point_button.clicked.connect(self.live_point_requested)
        self.compare_button.clicked.connect(self.accuracy_requested)
        self.import_button.clicked.connect(self._import_report)
        self.export_button.clicked.connect(self._export_report)
        self.comparison_source.currentIndexChanged.connect(self._render_comparison)
        self._describe_mapper()
        self._render_comparison()
        return page

    def _selection_changed(self):
        key = self.method.currentData()
        self.method_description.setText(METHODS[key][1])
        self.method_changed.emit(key)

    def _show_market(self, topic):
        title, description, links = MARKET[topic]
        self.market_title.setText(title)
        self.market_text.setText(description)
        self.market_sources.setText(" · ".join(f'<a href="{url}">{name}</a>' for name, url in links))

    def _describe_mapper(self):
        self.mapper_description.setText(MAPPERS[self.mapper.currentData()][1])

    def _change_algorithm(self):
        self._describe_mapper()
        self.algorithm_changed.emit(self.mapper.currentData())

    def set_gaze_active(self, algorithm):
        if (index := self.mapper.findData(algorithm)) != -1:
            with QSignalBlocker(self.mapper):
                self.mapper.setCurrentIndex(index)
            self._describe_mapper()

    def set_gaze_availability(self, *, can_calibrate, can_show_live, can_check):
        self.calibration_button.setEnabled(can_calibrate)
        self.live_point_button.setEnabled(can_show_live)
        self.compare_button.setEnabled(can_check)

    def _request_try(self):
        self.try_requested.emit(self.method.currentData(), self.dwell.value())

    def _request_trial(self):
        self.trial_requested.emit(self.method.currentData(), self.phrase.currentData(), self.dwell.value())

    def set_active(self, method, dwell_ms, model_label=""):
        with QSignalBlocker(self.method), QSignalBlocker(self.dwell):
            if self.method.findData(method) >= 0:
                self.method.setCurrentIndex(self.method.findData(method))
            self.dwell.setValue(dwell_ms)
        self.method_description.setText(METHODS[self.method.currentData()][1])
        self.active_model.setText(f"Модель ввода · {model_label}" if model_label else "Модель ввода ещё не настроена.")

    def set_availability(self, has_profile, can_compare):
        self.try_button.setEnabled(has_profile)
        self.trial_button.setEnabled(has_profile)
        self.compare_button.setEnabled(can_compare)
        self.availability.setText(
            "Длительность и ошибки сохраняются в отчёте. Текст черновика туда не попадает."
            if has_profile else "Чтобы попробовать режим взглядом, сначала настрой профиль."
        )

    def record_trial(self, report):
        trial = TrialEntry.from_report(report)
        self.trials.append(trial)
        self.trials = self.trials[-12:]
        with QSignalBlocker(self.trial_phrase):
            self.trial_phrase.setCurrentIndex(self.trial_phrase.findData(trial.phrase))
        self._render_trials()

    def _render_trials(self):
        phrase = self.trial_phrase.currentData()
        history = [entry for entry in self.trials if entry.phrase == phrase]
        if not history:
            self.trial_summary.setText("Для этой фразы пока нет завершённых замеров.")
            _put_rows(self.trial_table, [])
            return
        trial = history[-1]
        comparable = [row for row in history[:-1]
                      if row.method in METHODS and row.method != trial.method and row.comparable_to(trial)]
        if comparable:
            methods = ", ".join(sorted({METHODS[row.method][0] for row in comparable if row.method in METHODS}))
            self.trial_summary.setText(f"К последнему замеру есть сопоставимые прогоны · {methods}.")
        elif trial.camera_only:
            self.trial_summary.setText("Повтори эту фразу другим способом с тем же профилем, чтобы получить сравнение.")
        else:
            self.trial_summary.setText("Последний замер содержит ручной или смешанный ввод. Он показан отдельно.")
        rows = []
        for entry in reversed(history):
            title = METHODS[entry.method][0] if entry.method in METHODS else "—"
            rows.append((title, _format(entry.words_per_minute), _percent(entry.error_rate), _format(entry.corrections, 0),
                         _percent(entry.letter_hits), _format(entry.fps), entry.source_label))
        _put_rows(self.trial_table, rows)
        for row, entry in enumerate(reversed(history)):
            note = f"{entry.model or 'Модель не указана'} · выдержка {_format(entry.dwell_ms, 0, ' мс')}"
            for column in range(self.trial_table.columnCount()):
                item = self.trial_table.item(row, column)
                item.setToolTip(f"{item.text()} · {note}")

    def record_comparison(self, report):
        source = report.get("source")
        if source not in ("camera", "synthetic", "fixture"):
            return
        if source == "camera" and report.get("moving"):
            source = "moving"
        self.comparisons[source] = report
        with QSignalBlocker(self.comparison_source):
            self.comparison_source.setCurrentIndex(self.comparison_source.findData(source))
        self._render_comparison()

    def set_accuracy_history(self, reports):
        self.accuracy_history = [record for record in reports if isinstance(record, dict)][-40:]
        self._render_repeatability()

    def _render_repeatability(self):
        if self.comparison_source.currentData() in ("synthetic", "fixture"):
            self.repeatability_summary.clear()
            return
        moving = self.comparison_source.currentData() == "moving"
        records = [record for record in self.accuracy_history
                   if bool(record.get("moving")) == moving and record.get("profile_revision")
                   and record.get("session") and isinstance(record.get("normal"), dict)
                   and isinstance(record.get("head_shift"), dict)
                   and _numeric(record.get("camera_fps")) and isinstance(record.get("coverage"), dict)]
        if records:
            latest = records[-1]
            conditions = ("profile_revision", "algorithm", "coverage", "expected_per_pose")
            comparison = {}
            for record in records:
                if all(record.get(key) == latest.get(key) for key in conditions):
                    if abs(record["camera_fps"] - latest["camera_fps"]) <= max(2., .20 * latest["camera_fps"]):
                        comparison[record["session"]] = record
            errors = {pose: [value for record in comparison.values()
                             if (value := _numeric(record[pose].get("median_px"))) is not None]
                      for pose in ("normal", "head_shift")}
            if all(len(values) >= 2 for values in errors.values()):
                normal, shifted = errors.values()
                self.repeatability_summary.setText(
                    f"Последний профиль в {len(comparison)} сессиях · медиана серий "
                    f"{median(normal):.0f} px в обычной позе и {median(shifted):.0f} px со сдвигом головы. "
                    f"Разброс медиан {max(normal)-min(normal):.0f} и {max(shifted)-min(shifted):.0f} px."
                )
                return
        self.repeatability_summary.setText(
            "Повторяемость появится после проверок одного профиля в нескольких сессиях "
            "с одинаковым покрытием и близкой частотой камеры."
        )

    def _render_comparison(self):
        source = self.comparison_source.currentData()
        report = self.comparisons.get(source)
        self.export_button.setEnabled(bool(report))
        self.plot_reports = {}
        self.speed_reports = {}
        self._render_repeatability()
        if not report:
            hints = {
                "camera": "Нажми «Проверить взгляд», чтобы собрать контрольную серию с камеры.",
                "moving": "Движущаяся точка запускается из блока измерений.",
                "synthetic": "Синтетический пример запускается из блока измерений.",
                "fixture": "Открой JSON-отчёт, полученный при воспроизведении локального видео.",
            }
            self.comparison_summary.setText(hints[source])
            _put_rows(self.comparison_table, [])
            self.comparison_details.clear()
            self._set_plot_options()
            return
        available = report.get("algorithms", report)
        rows = []

        def append(name, pose, stats, mapper=None):
            mapper = mapper or {}
            self.plot_reports.setdefault(name, {})[pose] = stats
            coverage = mapper.get("coverage", {}).get(pose, {})
            count = _format(stats.get("count"), 0)
            if expected := coverage.get("expected"):
                count += f"/{expected}"
            rows.append((name, POSE_NAMES.get(pose, pose),
                         _format(stats.get("mean_px")), _format(stats.get("median_px")), _format(_p90(stats)),
                         _percent(stats.get("hit_rate")), count, _format(stats.get("rmse_px")),
                         _format(stats.get("p95_px")), _percent(stats.get("diagonal_fraction")),
                         _format(stats.get("jitter_px")), _format(mapper.get("mapper_ms_p95"), 3),
                         _format(mapper.get("fit_ms"), 2)))

        for pose, stats in report.get("active_model", {}).items():
            active = {"active": "Активная", "refit": "Переобученная"}.get(report.get("model_status"), "Пробная")
            mapper = MAPPERS.get(report.get("algorithm"), ("", ""))[0]
            append(f"{active} · {mapper}" if mapper else active, pose, stats)
        for identifier, (name, _) in MAPPERS.items():
            algorithm = available.get(identifier)
            if not algorithm:
                continue
            if algorithm.get("error"):
                name_cell = f"{name} · {algorithm['error']}"
                rows.append((name_cell, *["—"] * 12))
                continue
            if "all" in algorithm:
                self.speed_reports[name] = algorithm
            blocks = {"all": algorithm.get("all", {}), **algorithm.get("pose", {})}
            for pose, stats in blocks.items():
                if stats:
                    append(name, pose, stats, algorithm)
        coverage = report.get("coverage", {})
        if source in ("camera", "moving"):
            expected = report.get("expected_per_pose")
            suffix = " · ".join(f"{POSE_NAMES.get(pose, pose)} {count}" + (f"/{expected}" if expected else "")
                                for pose, count in coverage.items())
            task = "Движущаяся цель" if source == "moving" else "Отдельные контрольные фиксации"
            text = task + (f" · {suffix}." if suffix else ".")
            pose = report.get("observed_pose_change")
            if pose:
                yaw = _format(pose.get("yaw_deg_delta"), suffix="°")
                pitch = _format(pose.get("pitch_deg_delta"), suffix="°")
                text += f"  Изменение позы · поворот {yaw}, наклон {pitch}."
            self.comparison_summary.setText(text)
        elif source == "fixture":
            summary = "Общие кадры локальной записи."
            if report.get("error"):
                summary += f" {report['error']}"
            elif "algorithms" not in report:
                summary += " Экранных целей нет, доступны только метрики обработки."
            self.comparison_summary.setText(summary)
        else:
            self.comparison_summary.setText("Искусственные точки и признаки. Этот замер остаётся отдельно от проверки камерой.")
        _put_rows(self.comparison_table, rows)
        self._show_conditions(report)
        self._set_plot_options()

    def _show_conditions(self, report):
        size = report.get("screen_size")
        runtime = report.get("runtime", report)
        calibration = report.get("calibration_seconds")
        calibration_text = _format(calibration, suffix=" с")
        fps = runtime.get("fps_median", report.get("decode_and_processing_fps", report.get("uncapped_fps")))
        fps_name = "Обработано" if report.get("source") == "fixture" else "Частота обработки"
        parts = [
            f"Экран · {' × '.join(map(str, size)) + ' px' if size else '—'}",
            f"Калибровка · {calibration_text}",
            f"{fps_name} · {_format(fps, suffix=' кадр/с')}",
            f"Наблюдения с признаками · {_format(runtime.get('valid_frames_pct'), suffix='%')}",
            f"Обработка кадра P95 · {_format(runtime.get('processing_ms_p95'), suffix=' мс')}",
            f"От захвата до UI P95 · {_format(runtime.get('capture_to_ui_ms_p95'), suffix=' мс')}",
            f"CPU процесса · {_format(runtime.get('cpu_pct_process'), suffix='%')} · "
            f"RAM · {_format(runtime.get('rss_mib'), suffix=' МиБ')}",
        ]
        if (peak := runtime.get("rss_sampled_peak_mib")) is not None:
            parts.append(f"RAM во время воспроизведения · до {_format(peak, suffix=' МиБ')} по выборочным замерам")
        if report.get("frame_counts"):
            for pose, counts in report["frame_counts"].items():
                parts.append(f"{POSE_NAMES.get(pose, pose)} · кадры с признаками "
                             f"{counts.get('valid', '—')}/{counts.get('delivered', '—')}")
        if report.get("source") == "fixture" and (coverage := report.get("coverage")):
            expected = report.get("expected_per_pose", {})
            for pose, count in coverage.items():
                parts.append(f"{POSE_NAMES.get(pose, pose)} · фиксации {count}/{expected.get(pose, '—')}")
        if report.get("video_complete") is False:
            parts.append("Запись закончилась до последнего размеченного кадра.")
        angular = _format(report.get("angular_error_deg"), suffix="°")
        following = report.get("pursuit_lag_ms", report.get("estimated_lag_ms"))
        if following is None:
            following = report.get("active_model", {}).get("all", {}).get("lag_ms")
        parts += [
            f"Угловая ошибка · {angular} · задержка сопровождения · {_format(following, suffix=' мс')}",
            "Дрожание — разброс внутри фиксации. P95 прогноза учитывает только вычисление точки из признаков.",
        ]
        self.comparison_details.setText("\n".join(parts))

    def _set_plot_options(self):
        poses = list(dict.fromkeys(pose for blocks in self.plot_reports.values() for pose in blocks))
        with QSignalBlocker(self.plot_model), QSignalBlocker(self.plot_pose):
            name, pose = self.plot_model.currentData(), self.plot_pose.currentData()
            self.plot_model.clear()
            self.plot_pose.clear()
            for label in self.plot_reports:
                self.plot_model.addItem(label, label)
            for key in poses:
                self.plot_pose.addItem(POSE_NAMES.get(key, key), key)
            if (index := self.plot_model.findData(name)) >= 0:
                self.plot_model.setCurrentIndex(index)
            if (index := self.plot_pose.findData(pose or "all")) >= 0:
                self.plot_pose.setCurrentIndex(index)
        self._render_plot()

    def _render_plot(self):
        mode = self.plot_mode.currentData()
        name, pose = self.plot_model.currentData(), self.plot_pose.currentData()
        if mode != "speed" and pose not in self.plot_reports.get(name, {}) and self.plot_reports.get(name):
            pose = next(iter(self.plot_reports[name]))
            with QSignalBlocker(self.plot_pose):
                self.plot_pose.setCurrentIndex(self.plot_pose.findData(pose))
        self.plot_model.setEnabled(mode != "speed")
        stats = self.plot_reports.get(name, {}).get(pose, {})
        series = [(name, report.get("mapper_ms_p95"), self.plot_reports.get(name, {}).get(pose, {}).get("median_px"))
                  for name, report in self.speed_reports.items()]
        self.plot.set_data(mode, stats, series)

    def _import_report(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Открыть отчёт сравнения", "", "Отчёты JSON (*.json)")
        if not filename:
            return
        previous = self.comparisons.copy()
        source_index = self.comparison_source.currentIndex()
        try:
            report = json.loads(Path(filename).read_text(encoding="utf-8-sig"))
            if isinstance(report, dict) and "accuracy" in report and not report.get("source"):
                report = report["accuracy"]
            if not isinstance(report, dict) or report.get("source") not in ("camera", "synthetic", "fixture"):
                raise ValueError("Нужен JSON-отчёт сравнения")
            self.record_comparison(report)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            self.comparisons = previous
            self.comparison_source.setCurrentIndex(source_index)
            self._render_comparison()
            self.comparison_summary.setText(f"Не удалось открыть отчёт. {error}")

    def _export_report(self):
        report = self.comparisons.get(self.comparison_source.currentData())
        if not report:
            return
        filename, _ = QFileDialog.getSaveFileName(self, "Сохранить отчёт сравнения",
                                                  "gaze-comparison.json", "Отчёты JSON (*.json)")
        if filename:
            try:
                encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
                Path(filename).write_text(encoded + "\n", encoding="utf-8")
            except (OSError, ValueError, TypeError) as error:
                self.comparison_summary.setText(f"Не удалось сохранить отчёт. {error}")
