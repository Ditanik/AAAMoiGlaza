"""ФТ-3: контрастная экранная клавиатура с индикацией удержания взгляда.

Каждая клавиша — KeyButton: при взгляде пользователя заполняется
зелёной шкалой (progress 0..1); когда шкала доходит до конца — срабатывает
нажатие. Быстрые пролёты взгляда не успевают заполнить шкалу (dwell),
поэтому ложных нажатий нет.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget


class KeyButton(QWidget):
    """Одна клавиша. Рисует фон, заливку удержания и подпись."""

    def __init__(self, key_id: str, label: str, kind: str = "char",
                 stretch: int = 1, font_pt: int = 30, parent=None) -> None:
        super().__init__(parent)
        self.key_id = key_id
        self.kind = kind            # char | service | space | special
        self.base_label = label     # нижний регистр
        self.label = label
        self._stretch = stretch
        self._progress = 0.0
        self._flash = 0             # мс после срабатывания
        self._font = QFont("Segoe UI", font_pt)
        if kind in ("char", "space"):
            self._font.setBold(True)
        self.setMinimumSize(64, 64)
        self.setCursor(Qt.CursorShape.BlankCursor)

    def set_label(self, label: str) -> None:
        self.label = label
        self.update()

    def set_upper(self, upper: bool) -> None:
        if self.kind == "char":
            self.label = self.base_label.upper() if upper else self.base_label
            self.update()

    def set_progress(self, frac: float) -> None:
        frac = max(0.0, min(1.0, frac))
        if frac != self._progress:
            self._progress = frac
            self.update()

    def do_flash(self) -> None:
        self._flash = 160
        self._progress = 1.0
        self.update()

    def tick_flash(self, dt_ms: int) -> None:
        if self._flash > 0:
            self._flash = max(0, self._flash - dt_ms)
            if self._flash == 0:
                self._progress = 0.0
            self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.rect().adjusted(3, 3, -3, -3)

        # Фон
        if self._flash > 0:
            bg = QColor("#4caf50")
        elif self.kind == "service":
            bg = QColor("#2b2b38")
        elif self.kind == "space":
            bg = QColor("#22222c")
        else:
            bg = QColor("#26262f")
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(r, 12, 12)

        # Шкала удержания (ФТ-3)
        if 0.0 < self._progress < 1.0 and self._flash == 0:
            fw = int(r.width() * self._progress)
            fill = r.adjusted(0, 0, -(r.width() - fw), 0)
            p.setBrush(QColor(46, 204, 113, 165))
            p.drawRoundedRect(fill, 12, 12)

        # Рамка
        p.setPen(QPen(QColor("#4a4a5a"), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r, 12, 12)

        # Подпись
        p.setPen(QColor("#f2f2f5"))
        p.setFont(self._font)
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.label)


# --- Раскладка (ЙЦУКЕН) -------------------------------------------------------
LETTERS_1 = list("йцукенгшщзхъ")
LETTERS_2 = list("фывапролджэ")
LETTERS_3 = list("ячсмитьбюё")
DIGITS = list("1234567890,.")


class KeyboardWidget(QWidget):
    """Экранная клавиатура: строки + сервисные кнопки. Клавиша не нажимается
    сама — контроллер (app.py) сам решает, когда dwell-шкала заполнена."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.keys: dict[str, KeyButton] = []
        self.upper = False
        self._build()

    def _add(self, row: QHBoxLayout, key_id: str, label: str, kind: str = "char",
             stretch: int = 1, font_pt: int = 30) -> KeyButton:
        btn = KeyButton(key_id, label, kind=kind, stretch=stretch, font_pt=font_pt)
        row.addWidget(btn, stretch)
        self.keys.append(btn)
        return btn

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # Сервисная строка (ФТ-8 журнал/буфер, ФТ-10 пауза, перезапуск ФТ-2)
        svc = QHBoxLayout()
        svc.setSpacing(8)
        self._add(svc, "copy", "Копировать", "service", 2, 20)
        self._add(svc, "clear", "Очистить", "service", 2, 20)
        self._add(svc, "pause", "Пауза", "service", 2, 20)
        self._add(svc, "recalib", "Калибровка", "service", 2, 20)
        self._add(svc, "learn", "Обучение", "service", 2, 20)
        self._add(svc, "dwell-", "Удерж −", "service", 1, 18)
        self._add(svc, "dwell+", "Удерж +", "service", 1, 18)
        root.addLayout(svc)

        # Буквенные ряды
        for i, letters in enumerate((LETTERS_1, LETTERS_2, LETTERS_3)):
            row = QHBoxLayout()
            row.setSpacing(6)
            for ch in letters:
                self._add(row, f"ch:{ch}", ch, "char", 1, 30)
            if i == 2:  # в конце третьего ряда — удаление
                self._add(row, "back", "⌫", "service", 1, 30)
            root.addLayout(row)

        # Цифры и знаки
        row = QHBoxLayout()
        row.setSpacing(6)
        for ch in DIGITS:
            self._add(row, f"ch:{ch}", ch, "char", 1, 28)
        self._add(row, "ch:?", "?", "char", 1, 28)
        self._add(row, "ch:!", "!", "char", 1, 28)
        root.addLayout(row)

        # Нижняя строка: регистр, пробел, ввод
        row = QHBoxLayout()
        row.setSpacing(6)
        self._add(row, "reg", "РЕГ", "service", 2, 22)
        self._add(row, "ch: ", "ПРОБЕЛ", "space", 5, 24)
        self._add(row, "enter", "ВВОД", "service", 2, 22)
        root.addLayout(row)

    # --- API для контроллера -------------------------------------------------
    def key_at(self, global_pos) -> str | None:
        """key_id клавиши под глобальной точкой (или None)."""
        for btn in self.keys:
            if not btn.isVisible():
                continue
            local = btn.mapFromGlobal(global_pos)
            if btn.rect().contains(local):
                return btn.key_id
        return None

    def set_progress(self, key_id: str | None, frac: float) -> None:
        for btn in self.keys:
            btn.set_progress(frac if btn.key_id == key_id else 0.0)

    def flash(self, key_id: str) -> None:
        for btn in self.keys:
            if btn.key_id == key_id:
                btn.do_flash()

    def tick(self, dt_ms: int) -> None:
        for btn in self.keys:
            btn.tick_flash(dt_ms)

    def set_upper(self, upper: bool) -> None:
        self.upper = upper
        for btn in self.keys:
            btn.set_upper(upper)

    def set_paused(self, paused: bool) -> None:
        for btn in self.keys:
            if btn.key_id == "pause":
                btn.set_label("Продолжить" if paused else "Пауза")
