"""Local gaze keyboard, selection methods, and an editable draft."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import time

from PyQt6.QtCore import QPoint, QRect, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QGuiApplication, QPainter, QPalette, QPen, QTextCursor
from PyQt6.QtWidgets import (
    QApplication, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QSizePolicy, QVBoxLayout, QWidget,
)

from .external_input import ExternalInput, system_input
from .local_dictionary import LocalDictionary, normalize_word


ROWS = {
    "ru": ("йцукенгшщзхъ", "фывапролджэ", "ячсмитьбюё"),
    "en": ("qwertyuiop", "asdfghjkl", "zxcvbnm"),
}
GROUPS = {
    "ru": ("йцуке", "нгшщзх", "ъфывап", "ролджэ", "ячсмит", "ьбюё"),
    "en": ("qwert", "yuiop", "asdf", "ghjkl", "zxcv", "bnm"),
}
SYMBOL_ROWS = ("1234567890", ".,!?;:—()«»", "+-=/'\"@#%*")

# Small built-in lists keep prediction available offline without storing
# a user's text. Entries are handwritten and roughly ordered by utility.
COMMON_WORDS = {
    "ru": """
        привет спасибо пожалуйста хорошо здравствуйте сегодня завтра сейчас можно
        хочу нужно буду время есть очень как почему потому когда где пока готово
        помоги помогите помощь понимаю понимаю правильно конечно тоже вместе
        скажи скажите напиши напишите извините работает работа работает быстро
        медленно понятно спасибо добрый доброе утро вечер день ночи спокойной
        встреча встречаемся увидимся могу смогу нельзя удобно неудобно ничего
        кажется пожалуйста снова здесь там дома домой вода чай кофе есть пить
        телефон сообщение компьютер приложение окно клавиатура глаза взгляд
        заметка записать сохранить открыть закрыть выключить включить пауза
        повторить проверить сравнить выбрать продолжить исправить ошибка
        буква слово текст предложение вопрос ответ да нет пока ещё уже
        здесь сейчас хорошо отлично договорились обязательно возможно наверное
        нормально важное важные важно пример письмо получил получила друзья
        друг человек люди хочу спасибо расскажи про это эти этот эта
        мне тебе вам нам они мы вы она он это себя тебя меня вас есть был
        была было будут будет быть хочу долго скоро немного много больше меньше
        перед после один два три первый второй следующий утром завтра вечером
        через рядом дальше прямо налево направо пожалуйста приветствую
        начнём закончить началось закончил сделаю сделано понимаю уточнить
        замечательно доброго именно снова назад сразу позже
    """,
    "en": """
        hello thanks thank please yes no okay good morning evening night today
        tomorrow now can could will would need want have very when where how
        because maybe ready help sure really also together tell write sorry
        work works working fast slow understand right clear nice hi bye
        see see you later next soon wait here there home water tea coffee
        phone message computer app application window keyboard gaze eye eyes
        note save open close stop start pause check choose continue correct
        error word text sentence question answer the this that those these
        them their there it its your they my me we us her him he she is are
        was were be been being have had has did does do doing done make my
        made long much more less few some again before after one two three
        first second while during hour time minutes later early left right
        forward back here around now exactly please about with without current
        send sent writing finished check welcome best follow find new old
        possible impossible change learn news look looking sound words review
        thank thanks reply answers help helpful
    """,
}
NEXT_WORDS = {
    "ru": {
        "доброе": ("утро",), "добрый": ("день", "вечер"), "спокойной": ("ночи",),
        "спасибо": ("за", "большое"), "как": ("дела", "это", "можно"),
        "мне": ("нужно", "удобно", "кажется"), "до": ("встречи", "свидания"),
        "не": ("могу", "знаю", "понимаю"), "на": ("связи", "улице", "работе"),
        "я": ("могу", "буду", "хочу"),
    },
    "en": {
        "good": ("morning", "night", "evening"), "thank": ("you",), "how": ("are", "much"),
        "i": ("am", "can", "need", "want"), "see": ("you",), "you": ("are", "can"),
        "the": ("time", "app", "window"), "let": ("me", "us"), "can": ("you", "we"),
    },
}
WORD_END = re.compile(r"[^\W\d_]+$", re.UNICODE)
WORD_START = re.compile(r"^[^\W\d_]+", re.UNICODE)
WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
TIGHT_PUNCTUATION = ".,!?;:»)"


class Prediction:
    def __init__(self, personal: LocalDictionary) -> None:
        self.personal = personal
        self.vocabulary = {
            language: tuple(dict.fromkeys(words.split())) for language, words in COMMON_WORDS.items()
        }

    def _ranked(self, language: str, prefix: str, preceding: str) -> tuple[str, ...]:
        contextual = NEXT_WORDS[language].get(preceding.casefold(), ())
        personal = self.personal.suggestions(language) if prefix else ()
        ranked = dict.fromkeys((*personal, *contextual, *self.vocabulary[language]))
        if not prefix:
            return tuple(word for word in ranked if word != preceding.casefold())
        folded = prefix.casefold()
        return tuple(word for word in ranked if word.startswith(folded) and word != folded)

    def predict(self, language: str, prefix: str, preceding: str) -> tuple[tuple[str, ...], set[str]]:
        ranked = self._ranked(language, prefix, preceding)
        matches = ranked[:3]
        letters: dict[str, float] = {}
        length = len(prefix.casefold())
        for index, word in enumerate(ranked[:24]):
            letter = word[length]
            letters[letter] = letters.get(letter, 0.0) + 1 / (index + 2)
        likely = set(sorted(letters, key=letters.__getitem__, reverse=True)[:2])
        if prefix.isupper() and len(prefix) > 1:
            matches = tuple(word.upper() for word in matches)
        elif prefix and prefix[0].isupper():
            matches = tuple(word.capitalize() for word in matches)
        return matches, likely

@dataclass(frozen=True)
class WordContext:
    prefix: str
    suffix: str
    preceding: str
    next_character: str

    @property
    def current(self) -> str:
        return self.prefix + self.suffix


@dataclass
class TypingStats:
    actions: int = 0
    corrections: int = 0
    first_action: float | None = None
    last_action: float | None = None

    def record(self, correction: bool) -> None:
        now = time.monotonic()
        if self.first_action is None:
            self.first_action = now
        self.last_action = now
        self.actions += 1
        self.corrections += int(correction)


class Key(QPushButton):
    def __init__(self, token: str, label: str, kind: str = "keyButton") -> None:
        super().__init__(label)
        self.token = token
        self.progress = 0.0
        self.predicted = False
        self.blink_focus = False
        self.suggestion: str | None = None
        self.setObjectName(kind)
        self.setProperty("compactText", len(label) > 1)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        width_policy = QSizePolicy.Policy.Ignored if kind in {"keyButton", "suggestionButton"} else QSizePolicy.Policy.Expanding
        self.setSizePolicy(width_policy, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(38)
        self.setAccessibleName(label)

    def set_progress(self, progress: float) -> None:
        if abs(self.progress - progress) > 0.015 or (progress == 0 and self.progress != 0):
            self.progress = progress
            self.update()

    def minimumSizeHint(self) -> QSize:
        return QSize(max(24, self.fontMetrics().horizontalAdvance(self.text()) + 14), 38)

    def set_suggestion(self, word: str) -> None:
        self.suggestion = word
        self.setAccessibleName(word or "Нет подсказки")
        self.setToolTip(word)
        self.setEnabled(bool(word))
        self._fit_suggestion()

    def _fit_suggestion(self) -> None:
        label = self.fontMetrics().elidedText(self.suggestion, Qt.TextElideMode.ElideRight, max(0, self.width() - 24))
        if label != self.text():
            self.setText(label)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.suggestion is not None:
            self._fit_suggestion()

    def mark_predicted(self, enabled: bool) -> None:
        if self.predicted != enabled:
            self.predicted = enabled
            self.update()

    def set_blink_focus(self, enabled: bool) -> None:
        if self.blink_focus != enabled:
            self.blink_focus = enabled
            self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.progress == 0 and not self.predicted and not self.blink_focus:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        accent = self.palette().color(QPalette.ColorRole.Highlight)
        if self.blink_focus:
            painter.setPen(QPen(accent, 3))
            painter.drawRoundedRect(self.rect().adjusted(2, 2, -3, -3), 8, 8)
        painter.setPen(Qt.PenStyle.NoPen)
        if self.predicted:
            painter.setBrush(accent)
            painter.drawEllipse(self.width() - 14, 7, 7, 7)
        if self.progress > 0:
            painter.setBrush(accent)
            width = max(3, round((self.width() - 12) * self.progress))
            painter.drawRoundedRect(6, self.height() - 7, width, 3, 1, 1)


class TypingView(QWidget):
    key_committed = pyqtSignal(str)
    selection_committed = pyqtSignal(str, str)
    pause_changed = pyqtSignal(bool)
    method_changed = pyqtSignal(str)
    MIN_CONFIDENCE = 0.40
    MAX_FRAME_GAP = 0.19
    RELEASE_TIME = 0.10
    GESTURE_READY = 0.26
    GESTURE_MIN_QUALITY = 0.60
    GESTURE_MIN_DURATION = 0.22
    GESTURE_MAX_DURATION = 0.90
    GESTURE_MAX_GAP = 0.30

    def __init__(self, parent=None, *, dictionary_path: Path | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("typingPanel")
        self.method = "direct"
        self.language = "ru"
        self.upper = False
        self.symbols = False
        self.group: str | None = None
        self.paused = False
        self.dwell = 0.70
        self.stats = TypingStats()
        self.dictionary = LocalDictionary(dictionary_path)
        self.prediction = Prediction(self.dictionary)
        self.auto_space_position: int | None = None
        self.marked_letters: set[str] = set()
        self.keyboard: list[Key] = []
        self.letter_rows: list[QHBoxLayout] = []
        self.controls: list[Key] = []
        self.suggestions: tuple[str, ...] = ()
        self.progress_button: Key | None = None
        self.candidate: Key | None = None
        self.lock_rect: QRect | None = None
        self.release_started: float | None = None
        self.last_time: float | None = None
        self.last_point: QPoint | None = None
        self.held = 0.0
        self.blink_started: float | None = None
        self.blink_ended: float | None = None
        self.blink_last_closed: float | None = None
        self.blink_candidate: Key | None = None
        self.closed_frames = 0
        self.gesture_last_valid: float | None = None
        self.gesture_reacquired: float | None = None
        self.gesture_key: Key | None = None
        self.gesture_hint = ""
        self.camera_missing = False
        self.external = ExternalInput(system_input(), self)
        self._build()

    def _key(self, token: str, label: str, kind: str = "keyButton") -> Key:
        button = Key(token, label, kind)
        button.clicked.connect(lambda _checked=False, value=token: self.accept_token(value))
        return button

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        toolbar = QHBoxLayout()
        self.methods: dict[str, Key] = {}
        methods = (("direct", "Клавиши"), ("grouped", "Группы"), ("gesture", "Моргание"))
        for method, name in methods:
            button = self._key(f"method:{method}", name, "typingMode")
            button.setCheckable(True)
            button.setChecked(method == self.method)
            self.methods[method] = button
            toolbar.addWidget(button)
            self.controls.append(button)
        toolbar.addStretch()
        self.pause_button = self._key("pause", "Пауза", "typingControl")
        self.copy_button = self._key("copy", "Копировать", "typingControl")
        self.dictionary_button = self._key("dictionary", "Словарь", "typingControl")
        self.dictionary_button.setVisible(self.dictionary.path is not None)
        for button in (self.pause_button, self.copy_button, self.dictionary_button):
            toolbar.addWidget(button)
            self.controls.append(button)
        layout.addLayout(toolbar)

        self.dictionary_panel = QWidget()
        dictionary_layout = QVBoxLayout(self.dictionary_panel)
        dictionary_layout.setContentsMargins(0, 0, 0, 0)
        dictionary_layout.setSpacing(3)
        dictionary_row = QHBoxLayout()
        self.dictionary_toggle = self._key("dictionary:toggle", "Включить", "typingControl")
        self.dictionary_add = self._key("dictionary:add", "Добавить слово", "typingControl")
        self.dictionary_clear = self._key("dictionary:clear", "Очистить словарь", "typingControl")
        for button in (self.dictionary_toggle, self.dictionary_add, self.dictionary_clear):
            dictionary_row.addWidget(button)
            self.controls.append(button)
        dictionary_row.addStretch()
        dictionary_layout.addLayout(dictionary_row)
        self.dictionary_info = QLabel()
        self.dictionary_info.setTextFormat(Qt.TextFormat.PlainText)
        self.dictionary_info.setWordWrap(True)
        dictionary_layout.addWidget(self.dictionary_info)
        self.dictionary_panel.hide()
        layout.addWidget(self.dictionary_panel)

        self.text_edit = QPlainTextEdit()
        self.text_edit.setObjectName("typingDraft")
        self.text_edit.setPlaceholderText("Текст появится здесь")
        self.text_edit.setAccessibleName("Черновик")
        self.text_edit.setMinimumHeight(75)
        layout.addWidget(self.text_edit, 3)

        suggestion_row = QHBoxLayout()
        self.suggestion_buttons = [
            self._key(f"word:{index}", "—", "suggestionButton") for index in range(3)
        ]
        for button in self.suggestion_buttons:
            suggestion_row.addWidget(button, 1)
            self.controls.append(button)
        layout.addLayout(suggestion_row)

        self.grid = QGridLayout()
        self.grid.setSpacing(5)
        for column in range(12):
            self.grid.setColumnStretch(column, 1)
        for row in range(4):
            self.grid.setRowStretch(row, 1)
        layout.addLayout(self.grid, 7)

        footer = QHBoxLayout()
        self.status = QLabel()
        self.status.setObjectName("typingStatus")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(32)
        footer.addWidget(self.status, 1)
        self.pin_button = self._key("pin", "Выбрать окно", "typingControl")
        backend = self.external.backend
        self.send_button = self._key("send", backend.label if backend else "В другое окно", "typingControl")
        self.cancel_external = self._key("cancel_external", "Отменить ввод", "typingControl")
        self.pin_button.setToolTip("После нажатия переключись в нужное окно за 5 секунд.")
        self.send_button.setToolTip("После нажатия вернись в выбранное окно за 4 секунды. Esc отменяет.")
        for button in (self.pin_button, self.send_button, self.cancel_external):
            footer.addWidget(button)
            self.controls.append(button)
        layout.addLayout(footer)

        self.text_edit.textChanged.connect(self._draft_changed)
        self.text_edit.cursorPositionChanged.connect(self._draft_changed)
        self.external.status_changed.connect(self.status.setText)
        self.external.state_changed.connect(self._external_state)
        self._rebuild_keys()
        self._draft_changed()
        self._method_status()

    def set_options(self, *, dwell_ms: int) -> None:
        self.dwell = max(0.35, min(2.0, dwell_ms / 1000))
        self.reset_gaze()

    def set_external_enabled(self, enabled: bool) -> None:
        self.external.enabled = bool(enabled and self.external.backend is not None)
        if not self.external.enabled:
            self.external.stop()
        self._external_state()

    def set_method(self, method: str) -> None:
        if method not in self.methods:
            raise ValueError(f"Unknown typing method: {method}")
        for option, button in self.methods.items():
            button.setChecked(option == method)
        if method == self.method:
            return
        self.method, self.group, self.symbols = method, None, False
        self._rebuild_keys()
        self._method_status()
        self.method_changed.emit(method)

    def set_paused(self, paused: bool) -> None:
        if paused == self.paused:
            return
        self.paused = paused
        label = "Продолжить" if self.paused else "Пауза"
        self.pause_button.setText(label)
        self.pause_button.setAccessibleName(label)
        self.reset_gaze()
        if paused and (self.external.target or self.external.phase):
            self.external.stop()
        self._external_state()
        self._method_status()
        self.pause_changed.emit(paused)

    def emergency_stop(self) -> None:
        self.set_paused(True)
        self.external.stop("Ввод на паузе. Отправка в другое окно отключена.")
        self.reset_gaze()

    def camera_lost(self) -> None:
        """Cancel pending input after a stopped camera stream."""
        self.reset_gaze()
        if not self.camera_missing:
            self.camera_missing = True
            if not self.external.phase:
                self._method_status()

    def hideEvent(self, event) -> None:
        self.reset_gaze()
        if self.external.target or self.external.phase:
            self.external.stop()
        super().hideEvent(event)

    def _external_state(self) -> None:
        enabled = self.external.enabled
        busy = bool(self.external.phase)
        self.pin_button.setVisible(enabled)
        self.send_button.setVisible(enabled)
        self.cancel_external.setVisible(enabled and (busy or self.external.target is not None))
        self.pin_button.setEnabled(not busy and not self.paused)
        self.send_button.setEnabled(
            not busy and not self.paused and self.external.target is not None
            and not self.text_edit.document().isEmpty()
        )

    def _method_status(self) -> None:
        if self.paused:
            self.status.setText("Ввод на паузе")
        elif self.camera_missing:
            self.status.setText("Ввод взглядом ждёт камеру.")
        elif self.method == "gesture":
            self.status.setText("Посмотри на букву. Когда появится рамка, медленно моргни и снова посмотри на неё.")
        elif self.method == "grouped":
            self.status.setText("Задержи взгляд на группе, затем на букве.")
        else:
            self.status.setText("Задержи взгляд на клавише для выбора.")

    def _place(self, row: int, column: int, span: int, token: str, label: str) -> None:
        key = self._key(token, label)
        accessible = {
            "language": "Переключить язык", "case": "Изменить регистр", "symbols": "Сменить раскладку",
            "enter": "Ввод", "backspace": "Стереть предыдущий символ", "clear": "Очистить черновик",
            "undo": "Отменить последнее действие",
        }
        key.setAccessibleName(accessible.get(token, label))
        self.grid.addWidget(key, row, column, 1, span)
        self.keyboard.append(key)

    def _fill_letter_row(self, row: int, letters: str) -> None:
        if not letters:
            return
        layout = QHBoxLayout()
        layout.setSpacing(self.grid.spacing())
        self.grid.addLayout(layout, row, 0, 1, 12)
        self.letter_rows.append(layout)
        for character in letters:
            key = self._key(f"char:{character}", character)
            layout.addWidget(key, 1)
            self.keyboard.append(key)

    def _rebuild_keys(self) -> None:
        self.reset_gaze()
        for key in self.keyboard:
            self.grid.removeWidget(key)
            key.hide()
            key.deleteLater()
        self.keyboard.clear()
        for row in self.letter_rows:
            self.grid.removeItem(row)
            row.deleteLater()
        self.letter_rows.clear()
        if self.symbols or self.method != "grouped":
            for row, letters in enumerate(SYMBOL_ROWS if self.symbols else ROWS[self.language]):
                self._fill_letter_row(row, letters.upper() if self.upper else letters)
        elif self.group:
            letters = self.group.upper() if self.upper else self.group
            self._fill_letter_row(0, letters[:3])
            self._fill_letter_row(1, letters[3:])
            self._place(2, 0, 12, "group_back", "К группам")
        else:
            for index, group in enumerate(GROUPS[self.language]):
                label = " ".join(group.upper() if self.upper else group)
                self._place(index // 2, (index % 2) * 6, 6, f"group:{group}", label)

        controls = (
            (1, "language", "EN" if self.language == "ru" else "РУ"),
            (1, "case", "Аа" if self.language == "ru" else "Aa"),
            (1, "symbols", "АБВ" if self.symbols else "?123"),
            (4, "char: ", "Пробел"), (1, "enter", "Ввод"),
            (1, "backspace", "←"), (2, "undo", "Отмена"), (1, "clear", "×"),
        )
        column = 0
        for span, token, label in controls:
            self._place(3, column, span, token, label)
            column += span
        self.keyboard[-1].setToolTip("Очистить черновик. Действие можно отменить.")
        self._update_suggestions()

    def _context(self) -> WordContext:
        current = self.text_edit.textCursor()
        before = QTextCursor(current)
        before.setPosition(current.selectionStart())
        count = min(80, before.positionInBlock())
        if count:
            before.setPosition(before.position() - count, QTextCursor.MoveMode.KeepAnchor)
        context = before.selectedText()
        match = WORD_END.search(context)
        prefix = match.group() if match else ""
        preceding = WORDS.findall(context[:match.start()] if match else context)

        after = QTextCursor(current)
        after.setPosition(current.selectionEnd())
        count = min(80, after.block().length() - 1 - after.positionInBlock())
        if count:
            after.setPosition(after.position() + count, QTextCursor.MoveMode.KeepAnchor)
        right_text = after.selectedText()
        suffix = WORD_START.search(right_text) if not current.hasSelection() else None
        remaining = right_text[suffix.end():] if suffix else right_text
        return WordContext(prefix, suffix.group() if suffix else "", preceding[-1] if preceding else "", remaining[:1])

    def _update_suggestions(self) -> None:
        context = self._context()
        self.suggestions, self.marked_letters = self.prediction.predict(self.language, context.prefix, context.preceding)
        for index, button in enumerate(self.suggestion_buttons):
            word = self.suggestions[index] if index < len(self.suggestions) else ""
            button.set_suggestion(word)
        for key in self.keyboard:
            letters = key.token[5:] if key.token.startswith("char:") else key.token[6:] if key.token.startswith("group:") else ""
            key.mark_predicted(bool(self.marked_letters.intersection(letters.casefold())))

    def _dictionary_word(self) -> str:
        cursor = self.text_edit.textCursor()
        context = self._context()
        value = cursor.selectedText() if cursor.hasSelection() else context.current or context.preceding
        return normalize_word(self.language, value)

    def _update_dictionary(self, message: str = "") -> None:
        if self.dictionary_panel.isHidden():
            return
        enabled = self.dictionary.enabled
        self.dictionary_toggle.setText("Выключить" if enabled else "Включить")
        self.dictionary_toggle.setAccessibleName("Выключить личный словарь" if enabled else "Включить личный словарь")
        word = self._dictionary_word() if enabled else ""
        self.dictionary_add.setEnabled(bool(word))
        self.dictionary_add.setToolTip(f"Запомнить «{word}»" if word else "Выбери слово в черновике")
        self.dictionary_add.setAccessibleName(f"Добавить «{word}» в словарь" if word else "Добавить слово")
        self.dictionary_clear.setEnabled(self.dictionary.count > 0)
        basic = f"Слов в словаре: {self.dictionary.count}. Слова сохраняются по кнопке «Добавить слово»."
        self.dictionary_info.setText(message or basic)

    def _dictionary_action(self, token: str) -> None:
        if self.dictionary.path is None:
            return
        self.reset_gaze()
        if token == "dictionary":
            self.dictionary_panel.setVisible(self.dictionary_panel.isHidden())
            self._update_dictionary()
            return
        if self.dictionary_panel.isHidden():
            return
        try:
            if token == "dictionary:toggle":
                self.dictionary.set_enabled(not self.dictionary.enabled)
            elif token == "dictionary:add":
                self.dictionary.add(self.language, self._dictionary_word())
            elif token == "dictionary:clear":
                self.dictionary.clear()
        except ValueError as error:
            self._update_dictionary(str(error))
            return
        except OSError:
            self._update_dictionary("Не удалось обновить локальный словарь.")
            return
        self._update_suggestions()
        self._update_dictionary()

    def _draft_changed(self) -> None:
        self.reset_gaze()
        self.auto_space_position = None
        self._update_suggestions()
        self._update_dictionary()
        self.copy_button.setEnabled(not self.text_edit.document().isEmpty())
        self._external_state()

    def accept_token(self, token: str, *, source: str = "manual") -> None:
        if token == "pause":
            self.set_paused(not self.paused)
            return
        if token == "cancel_external":
            self.external.stop()
            return
        if token.startswith("method:") and not self.external.phase:
            self.set_method(token.removeprefix("method:"))
            return
        if (token == "dictionary" or token.startswith("dictionary:")) and not self.external.phase:
            self._dictionary_action(token)
            return
        if self.paused or self.external.phase:
            return
        if len(token) == 1:
            token = f"char:{token}"
        if token.startswith("group:"):
            group = token.removeprefix("group:")
            if self.method == "grouped" and not self.symbols and group in GROUPS[self.language]:
                self.group = group
                self._rebuild_keys()
        elif token in {"group_back", "language", "case", "symbols"}:
            if token == "language":
                self.language = "en" if self.language == "ru" else "ru"
            if token == "case":
                self.upper = not self.upper
            if token == "symbols":
                self.symbols = not self.symbols
            self.group = None
            self._rebuild_keys()
            self._update_dictionary()
        elif token == "copy":
            if not self.text_edit.document().isEmpty():
                QGuiApplication.clipboard().setText(self.text_edit.toPlainText())
                self.status.setText("Черновик скопирован.")
        elif token == "pin":
            self.external.pin()
        elif token == "send":
            self.external.send(self.text_edit.toPlainText())
        else:
            self._edit(token, source)

    def _edit(self, token: str, source: str) -> None:
        cursor = self.text_edit.textCursor()
        value = ""
        suggestion_space = False
        correction = token in {"backspace", "undo", "clear"}
        if token.startswith("char:") and len(token) == 6:
            value = token[5:]
            if not cursor.hasSelection() and cursor.position() == self.auto_space_position:
                if value == " ":
                    self.auto_space_position = None
                    return
                if value in TIGHT_PUNCTUATION:
                    cursor.movePosition(QTextCursor.MoveOperation.Left, QTextCursor.MoveMode.KeepAnchor)
        elif token == "enter":
            value = "\n"
        elif token.startswith("word:"):
            if token not in {"word:0", "word:1", "word:2"}:
                return
            index = int(token[5:])
            if index >= len(self.suggestions):
                return
            context = self._context()
            following = context.suffix[:1] if context.suffix and not context.prefix else context.next_character
            suggestion_space = not following or (not following.isspace() and following not in TIGHT_PUNCTUATION)
            value = self.suggestions[index][len(context.prefix):] + (" " if suggestion_space else "")
            if context.suffix and context.prefix:
                units = len(context.suffix.encode("utf-16-le")) // 2
                cursor.setPosition(cursor.position() + units, QTextCursor.MoveMode.KeepAnchor)
        elif not correction:
            return
        document = self.text_edit.document()
        revision = document.revision()
        if token == "undo":
            self.text_edit.undo()
        else:
            cursor.beginEditBlock()
            if token == "backspace":
                cursor.deletePreviousChar()
            elif token == "clear":
                cursor.select(QTextCursor.SelectionType.Document)
                cursor.removeSelectedText()
            else:
                cursor.insertText(value)
            cursor.endEditBlock()
            self.text_edit.setTextCursor(cursor)
            self.auto_space_position = cursor.position() if suggestion_space else None
        if document.revision() == revision:
            return
        self.stats.record(correction)
        action = value if value else token
        self.key_committed.emit(action)
        self.selection_committed.emit(action, source)
        if self.method == "grouped" and self.group is not None and value:
            self.group = None
            self._rebuild_keys()

    def _show_progress(self, key: Key | None, progress: float = 0.0) -> None:
        if self.progress_button is not None and self.progress_button is not key:
            self.progress_button.set_progress(0.0)
        self.progress_button = key
        if key is not None:
            key.set_progress(progress)

    def reset_gaze(self) -> None:
        """Cancel ongoing selection, retaining the release guard after a commit."""
        self._show_progress(None)
        self._show_gesture(None)
        self.candidate = None
        self.last_time = self.last_point = None
        self.held = 0.0
        self.release_started = None
        self._clear_blink()
        self.gesture_last_valid = None

    def _clear_blink(self) -> None:
        self.blink_started = self.blink_ended = self.blink_last_closed = None
        self.blink_candidate = None
        self.closed_frames = 0
        self.gesture_reacquired = None

    def _show_gesture(self, key: Key | None, instruction: str = "") -> None:
        if key is not self.gesture_key:
            if self.gesture_key is not None:
                self.gesture_key.set_blink_focus(False)
            self.gesture_key = key
            if key is not None:
                key.set_blink_focus(True)
        hint = f"«{key.suggestion or key.text()}» · {instruction}" if key is not None else ""
        if hint == self.gesture_hint:
            return
        previous, self.gesture_hint = self.gesture_hint, hint
        if hint:
            self.status.setText(hint)
        elif self.status.text() == previous:
            self._method_status()

    def _eligible(self, key: Key) -> bool:
        if not key.isVisible() or not key.isEnabled():
            return False
        if self.external.phase:
            return key is self.cancel_external
        return not self.paused or key is self.pause_button

    @staticmethod
    def _rect(key: Key) -> QRect:
        return QRect(key.mapToGlobal(QPoint(0, 0)), key.size())

    def _target_at(self, point: QPoint) -> Key | None:
        # A small boundary margin makes adjacent keys less sensitive to
        # noise while the user is already fixating a key.
        if self.candidate is not None and self._eligible(self.candidate):
            if self._rect(self.candidate).adjusted(-3, -3, 3, 3).contains(point):
                return self.candidate
        for key in (*self.keyboard, *self.controls):
            if self._eligible(key) and self._rect(key).contains(point):
                return key
        return None

    def _release_ready(self, point: QPoint, timestamp: float) -> bool:
        if self.lock_rect is None:
            return True
        if self.lock_rect.contains(point):
            self.release_started = None
            return False
        if self.release_started is None:
            self.release_started = timestamp
            return False
        if timestamp - self.release_started < self.RELEASE_TIME:
            return False
        self.lock_rect = None
        self.release_started = None
        return True

    def _activate(self, key: Key) -> None:
        # A fresh fixation and a fresh blink already guard repeated gesture input.
        self.lock_rect = None if self._requires_gesture(key) else self._rect(key).adjusted(-3, -3, 3, 3)
        self.reset_gaze()
        self.accept_token(key.token, source="gaze")

    def _requires_gesture(self, key: Key) -> bool:
        return self.method == "gesture" and (
            key.token.startswith(("char:", "word:")) or key.token in {"enter", "backspace", "undo"}
        )

    def _gesture_missing(self, timestamp: float) -> None:
        recent = self.blink_last_closed if self.blink_started is not None else self.gesture_last_valid
        if recent is None or timestamp - recent > self.GESTURE_MAX_GAP:
            self.reset_gaze()
        else:
            self.last_time = timestamp
            self.last_point = None

    def _closed_frame(self, timestamp: float, quality: float) -> None:
        if not math.isfinite(quality) or quality < self.GESTURE_MIN_QUALITY:
            self._gesture_missing(timestamp)
            return
        if self.blink_ended is not None:
            self.reset_gaze()
        if self.blink_last_closed is not None and timestamp - self.blink_last_closed > self.GESTURE_MAX_GAP:
            self.reset_gaze()
        if self.blink_started is None:
            self.blink_started = timestamp
            self.blink_candidate = (
                self.candidate if self.candidate is not None and self._requires_gesture(self.candidate)
                and self.held >= self.GESTURE_READY and self.gesture_last_valid is not None
                and timestamp - self.gesture_last_valid <= self.GESTURE_MAX_GAP else None
            )
        duration = timestamp - self.blink_started
        if duration > self.GESTURE_MAX_DURATION:
            self.reset_gaze()
            return
        self.closed_frames += 1
        self.blink_last_closed = timestamp
        if self.blink_candidate is not None:
            self._show_progress(self.blink_candidate, min(1.0, 0.72 + duration))
            if self.closed_frames >= 3 and duration >= self.GESTURE_MIN_DURATION:
                self._show_gesture(self.blink_candidate, "открой глаза и удержи взгляд на клавише")
        self.last_time = timestamp

    def _finish_blink(self, point: QPoint | None, reliable_open: bool, timestamp: float) -> bool:
        """Return whether this observation has been handled as part of a blink."""
        selected = self.blink_candidate
        if self.blink_ended is None:
            if not reliable_open:
                self._gesture_missing(timestamp)
                return True
            if timestamp - self.blink_last_closed > self.GESTURE_MAX_GAP:
                self.reset_gaze()
                return False
            self.blink_ended = timestamp
        same_key = (
            point is not None and selected is not None and self._eligible(selected)
            and self._rect(selected).contains(point)
        )
        valid = (
            selected is not None and self.closed_frames >= 3
            and self.blink_last_closed - self.blink_started >= self.GESTURE_MIN_DURATION
            and self.blink_ended - self.blink_started <= self.GESTURE_MAX_DURATION
        )
        if not valid:
            self._clear_blink()
            if same_key:
                # Ignore a normal blink without forcing the user to aim again.
                self.last_point = point
                self.gesture_last_valid = self.last_time = timestamp
                self._show_progress(selected, 0.72)
                self._show_gesture(selected, "готово к медленному морганию")
                return True
            self.reset_gaze()
            return False
        if timestamp - self.blink_ended > self.GESTURE_MAX_GAP or (point is not None and not same_key):
            self.reset_gaze()
            return False
        self.last_time = timestamp
        if point is None:
            self.gesture_reacquired = None
        elif self.gesture_reacquired is None:
            self.gesture_reacquired = timestamp
        elif timestamp - self.gesture_reacquired >= 0.02:
            self._activate(selected)
        return True

    def observe(
        self, screen_position: tuple[float, float] | None, confidence: float, timestamp: float,
        *, blink: bool = False, eye_closed: tuple[bool, bool] | None = None, frame_quality: float | None = None,
    ) -> None:
        """Feed a fresh observation in global Qt coordinates.

        Frame quality can establish that the eyes reopened while the prediction
        is unavailable. Older callers pass frame quality as confidence on closure.
        """
        if (not self.isVisible() or not self.window().isActiveWindow()
                or QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None):
            self.reset_gaze()
            return
        if not math.isfinite(timestamp):
            self.reset_gaze()
            return
        if self.last_time is not None and timestamp == self.last_time:
            return
        elapsed = timestamp - self.last_time if self.last_time is not None else 0.0
        gesture = self.method == "gesture"
        max_gap = self.GESTURE_MAX_GAP if gesture else self.MAX_FRAME_GAP
        if elapsed < 0 or elapsed > max_gap:
            self.reset_gaze()
            elapsed = 0.0
        closed = blink or (eye_closed is not None and any(eye_closed))
        if blink or (gesture and closed):
            if gesture:
                self._closed_frame(timestamp, confidence if frame_quality is None else frame_quality)
            else:
                self.reset_gaze()
            return
        point = None
        if (screen_position is not None and math.isfinite(confidence) and confidence >= self.MIN_CONFIDENCE
                and all(math.isfinite(value) for value in screen_position)):
            point = QPoint(*(round(value) for value in screen_position))
        if point is not None and self.camera_missing:
            self.camera_missing = False
            if not self.external.phase:
                self._method_status()
        if self.blink_started is not None:
            reliable_open = point is not None or (
                frame_quality is not None and math.isfinite(frame_quality) and frame_quality >= self.GESTURE_MIN_QUALITY
            )
            if self._finish_blink(point, reliable_open, timestamp):
                return
            elapsed = 0.0
        if point is None:
            if gesture:
                self._gesture_missing(timestamp)
            else:
                self.reset_gaze()
            return
        if (gesture and self.gesture_last_valid is not None
                and timestamp - self.gesture_last_valid > self.GESTURE_MAX_GAP):
            self.reset_gaze()
            elapsed = 0.0
        if not self._release_ready(point, timestamp):
            self.last_time = timestamp
            return
        target = self._target_at(point)
        if target is not self.candidate:
            self.candidate, self.held = target, 0.0
        elif target is not None and self.last_point is not None:
            motion = (point - self.last_point).manhattanLength()
            stable = motion <= 0.45 * min(target.width(), target.height())
            if stable:
                # Poor confidence slows a selection. Inter-frame pauses never
                # count toward its duration.
                self.held += elapsed * min(1.0, 0.56 + 0.55 * confidence)
            else:
                self.held = 0.0
        self.last_point, self.last_time = point, timestamp
        if target is None:
            self.gesture_last_valid = None
            self._show_gesture(None)
            self._show_progress(None)
            return
        if self._requires_gesture(target):
            self.gesture_last_valid = timestamp
            ready = self.held >= self.GESTURE_READY
            self._show_gesture(target if ready else None, "готово к медленному морганию")
            self._show_progress(target, 0.72 * min(1.0, self.held / self.GESTURE_READY))
            return
        self.gesture_last_valid = None
        self._show_gesture(None)
        duration = self.dwell
        if target.token in {"pin", "send", "clear", "dictionary:toggle", "dictionary:add", "dictionary:clear"}:
            duration = max(duration, 1.65)
        elif target.token == "pause" and self.paused:
            duration = max(duration, 1.0)
        self._show_progress(target, min(1.0, self.held / duration))
        if self.held >= duration:
            self._activate(target)
