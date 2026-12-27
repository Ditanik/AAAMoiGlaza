"""Published gaze input approaches and comparable trials on the local keyboard."""

from dataclasses import dataclass
import math
from statistics import median

from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QPushButton, QSpinBox, QTabWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from .benchmark import PHRASES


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
}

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
    compare_requested = pyqtSignal()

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
        self.set_active("direct", dwell_ms)
        self.set_availability(False, False)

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

    def _build_comparisons(self):
        page, layout = _card()
        self.mapper = QComboBox()
        self.mapper.setAccessibleName("Модель для чтения описания")
        for method, (title, _) in MAPPERS.items():
            self.mapper.addItem(title, method)
        mapper_label = QLabel("Как модели определяют точку взгляда")
        mapper_label.setBuddy(self.mapper)
        layout.addWidget(mapper_label)
        layout.addWidget(self.mapper)
        self.mapper_description = _label("")
        layout.addWidget(self.mapper_description)
        actions = QHBoxLayout()
        self.compare_button = _button("Проверить взгляд", primary=True)
        actions.addWidget(self.compare_button)
        actions.addStretch(1)
        self.comparison_source = QComboBox()
        self.comparison_source.setAccessibleName("Источник сравнения моделей")
        self.comparison_source.addItem("Камера · фиксации", "camera")
        self.comparison_source.addItem("Камера · движение", "moving")
        self.comparison_source.addItem("Синтетический пример", "synthetic")
        actions.addWidget(self.comparison_source)
        layout.addLayout(actions)
        self.comparison_summary = _label("")
        layout.addWidget(self.comparison_summary)
        self.comparison_table = _table(("Модель", "Поза", "Средняя, px", "Медиана, px", "P90, px", "В цели", "Точки"))
        layout.addWidget(self.comparison_table)
        self.repeatability_summary = _label("", "small")
        layout.addWidget(self.repeatability_summary)
        layout.addStretch(1)
        self.mapper.currentIndexChanged.connect(self._describe_mapper)
        self.compare_button.clicked.connect(self.compare_requested)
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
        if source not in ("camera", "synthetic"):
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
        if self.comparison_source.currentData() == "synthetic":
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
        self._render_repeatability()
        if not report:
            hints = {
                "camera": "Нажми «Проверить взгляд», чтобы собрать контрольную серию с камеры.",
                "moving": "Движущаяся точка запускается из блока измерений.",
                "synthetic": "Синтетический пример запускается из блока измерений.",
            }
            self.comparison_summary.setText(hints[source])
            _put_rows(self.comparison_table, [])
            return
        pose_names = {"normal": "Обычная", "head_shift": "Сдвиг головы", "all": "Все"}
        available = report.get("algorithms", report)
        rows = []

        def append(name, pose, stats):
            rows.append((name, pose_names.get(pose, pose),
                         _format(stats.get("mean_px")), _format(stats.get("median_px")), _format(_p90(stats)),
                         _percent(stats.get("hit_rate")), _format(stats.get("count"), 0)))

        for pose, stats in report.get("active_model", {}).items():
            active = "Активная" if report.get("model_status") == "active" else "Пробная"
            mapper = MAPPERS.get(report.get("algorithm"), ("", ""))[0]
            append(f"{active} · {mapper}" if mapper else active, pose, stats)
        for identifier, (name, _) in MAPPERS.items():
            algorithm = available.get(identifier)
            if not algorithm:
                continue
            blocks = {"all": algorithm.get("all", {}), **algorithm.get("pose", {})}
            for pose, stats in blocks.items():
                if stats:
                    append(name, pose, stats)
        coverage = report.get("coverage", {})
        if source in ("camera", "moving"):
            expected = report.get("expected_per_pose")
            suffix = " · ".join(f"{pose_names.get(pose, pose)} {count}" + (f"/{expected}" if expected else "")
                                for pose, count in coverage.items())
            task = "Движущаяся цель" if source == "moving" else "Отдельные контрольные фиксации"
            text = task + (f" · {suffix}." if suffix else ".")
            pose = report.get("observed_pose_change")
            if pose:
                yaw = _format(pose.get("yaw_deg_delta"), suffix="°")
                pitch = _format(pose.get("pitch_deg_delta"), suffix="°")
                text += f"  Изменение позы · поворот {yaw}, наклон {pitch}."
            self.comparison_summary.setText(text)
        else:
            self.comparison_summary.setText("Искусственные точки и признаки. Этот замер остаётся отдельно от проверки камерой.")
        _put_rows(self.comparison_table, rows)
