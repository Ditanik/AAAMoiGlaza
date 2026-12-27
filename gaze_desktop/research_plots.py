"""Small Qt plots for held-out research data."""

import math
from statistics import median

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QWidget


def _number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _point(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(_number(axis) and axis <= 1 for axis in value))


def _values(stats, key):
    value = stats.get(key)
    return value if isinstance(value, (list, tuple)) else ()


class ComparisonPlot(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(190)
        self.setAccessibleName("График контрольных ошибок модели")
        self.mode = "errors"
        self.stats = {}
        self.series = []

    def set_data(self, mode, stats, series):
        self.mode, self.stats, self.series = mode, stats, series
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        text = self.palette().text().color()
        painter.fillRect(self.rect(), self.palette().base())
        painter.setPen(text)
        area = QRectF(46, 26, max(1, self.width() - 70), max(1, self.height() - 64))
        if self.mode == "map":
            shown = self._map(painter, area, text)
        elif self.mode == "speed":
            shown = self._speed(painter, area, text)
        else:
            shown = self._errors(painter, area, text)
        if not shown:
            painter.setPen(text)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Недостаточно данных для графика")

    def _axes(self, painter, rect, text, label, footnote):
        painter.setPen(text)
        painter.drawText(QPointF(rect.left(), rect.top() - 8), label)
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        painter.drawLine(rect.topLeft(), rect.bottomLeft())
        painter.drawText(QPointF(rect.left(), rect.bottom() + 21), footnote)

    def _errors(self, painter, rect, text):
        errors = [value if _number(value) else None for value in _values(self.stats, "errors_px")]
        finite = [value for value in errors if value is not None]
        if not finite:
            return False
        limit = max(1., max(finite) * 1.12)
        self._axes(painter, rect, text, f"Ошибка, px · шкала до {limit:.0f}",
                   f"Контрольные фиксации · {len(finite)} из {len(errors)} с измерением")
        width = rect.width() / len(errors)
        for index, value in enumerate(errors):
            if value is not None:
                height = max(2., rect.height() * value / limit)
                painter.fillRect(QRectF(rect.left() + width * (index + .2), rect.bottom() - height,
                                        width * .6, height), self.palette().highlight())
        return True

    def _map(self, painter, rect, text):
        targets = _values(self.stats, "targets_xy")
        predicted = _values(self.stats, "predicted_xy")
        errors = _values(self.stats, "errors_px")
        pairs = [(target, actual, error) for target, actual, error in zip(targets, predicted, errors)
                 if _point(target) and _point(actual) and _number(error)]
        if not pairs:
            return False
        grouped = {}
        for (x, y), _, error in pairs:
            cell = min(int(x * 3), 2), min(int(y * 3), 2)
            grouped.setdefault(cell, []).append(error)
        maximum = max(1., max(median(values) for values in grouped.values()))
        width, height = rect.width() / 3, rect.height() / 3
        for row in range(3):
            for col in range(3):
                cell = QRectF(rect.left() + width * col, rect.top() + height * row, width, height)
                values = grouped.get((col, row))
                if values:
                    value = median(values)
                    shade = QColor("#ef6767")
                    shade.setAlpha(45 + int(120 * value / maximum))
                    painter.fillRect(cell, shade)
                    label = f"{value:.0f} px ({len(values)})"
                else:
                    label = "—"
                painter.setPen(QPen(text, .4))
                painter.drawRect(cell)
                painter.drawText(cell.adjusted(5, 2, 0, 0), Qt.AlignmentFlag.AlignLeft, label)
        painter.drawText(QPointF(rect.left(), rect.top() - 8), "Медиана ошибки и число проверок по зонам")
        painter.drawText(QPointF(rect.left(), rect.bottom() + 21), "Линия от центра цели к предсказанию")
        for (x, y), (px, py), _ in pairs:
            target = QPointF(rect.left() + x * rect.width(), rect.top() + y * rect.height())
            actual = QPointF(rect.left() + px * rect.width(), rect.top() + py * rect.height())
            painter.setPen(QPen(text, 1))
            painter.drawEllipse(target, 3, 3)
            painter.drawLine(target, actual)
            painter.setPen(QPen(self.palette().highlight().color(), 3))
            painter.drawPoint(actual)
        return True

    def _speed(self, painter, rect, text):
        measured = [(name, latency, error) for name, latency, error in self.series
                    if _number(latency) and _number(error)]
        if not measured:
            return False
        max_ms = max(.001, max(latency for _, latency, _ in measured) * 1.4)
        max_error = max(1., max(error for _, _, error in measured) * 1.28)
        self._axes(painter, rect, text, f"Медиана ошибки, px · шкала до {max_error:.0f}",
                   f"P95 прогноза, мс · шкала до {max_ms:.3f}")
        labels = []
        for name, latency, error in sorted(measured, key=lambda item: item[2], reverse=True):
            point = QPointF(rect.left() + latency / max_ms * rect.width(),
                            rect.bottom() - error / max_error * rect.height())
            painter.setPen(QPen(self.palette().highlight().color(), 7))
            painter.drawPoint(point)
            painter.setPen(text)
            pop = f"{name} · {latency:.3f} мс · {error:.0f} px"
            font = painter.fontMetrics()
            label = QRectF(max(rect.left(), min(point.x() + 6, self.width() - font.horizontalAdvance(pop) - 5)),
                           max(rect.top(), point.y() - font.height() - 5),
                           font.horizontalAdvance(pop), font.height())
            for existing in labels:
                if label.intersects(existing):
                    label.moveTop(existing.bottom() + 2)
            labels.append(label)
            if label.top() > point.y() + 3:
                painter.drawLine(point, label.topLeft())
            painter.drawText(label, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, pop)
        return True
