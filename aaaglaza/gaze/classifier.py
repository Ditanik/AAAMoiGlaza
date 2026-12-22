"""Классификация направления взгляда и состояния моргания.

Работает по сглаженным отношениям h_ratio / v_ratio из features.py:
- горизонталь: h < 0.5 − threshold → взгляд влево (на зеркальном кадре),
  h > 0.5 + threshold → вправо, иначе — центр;
- вертикаль:   v < 0.5 − threshold → вверх, v > 0.5 + threshold → вниз;
- моргание:    EAR ниже порога.

Важно: с версии формата 4 v_ratio измеряется поперёк линии уголков глаза
(0.5 = сама линия), поэтому у конкретного человека «нейтральное» значение
может быть не 0.5, а, например, 0.44. Пороги и центр подбираются по человеку;
модуль в приложении не используется (оставлен для отладочного стенда).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GazeState:
    direction: str        # "left" | "right" | "up" | "down" | "center"
    is_blink: bool        # True, если глаза закрыты
    h: float              # сглаженное горизонтальное отношение
    v: float              # сглаженное вертикальное отношение
    ear: float            # сглаженный EAR


class DirectionClassifier:
    """Маппит (h, v, ear) → направление взгляда и моргание."""

    DIRECTIONS = ("left", "right", "up", "down", "center")

    def __init__(
        self,
        h_threshold: float = 0.10,   # отклонение от 0.5 для «влево/вправо»
        v_threshold: float = 0.10,   # отклонение от 0.5 для «вверх/вниз»
        blink_ear: float = 0.16,     # порог EAR для моргания
    ) -> None:
        self.h_threshold = h_threshold
        self.v_threshold = v_threshold
        self.blink_ear = blink_ear

    def classify(self, h: float, v: float, ear: float) -> GazeState:
        is_blink = ear < self.blink_ear

        # При моргании направление не имеет смысла — держим «center»
        if is_blink:
            direction = "center"
        elif h < 0.5 - self.h_threshold:
            direction = "left"
        elif h > 0.5 + self.h_threshold:
            direction = "right"
        elif v < 0.5 - self.v_threshold:
            direction = "up"
        elif v > 0.5 + self.v_threshold:
            direction = "down"
        else:
            direction = "center"

        return GazeState(direction=direction, is_blink=is_blink, h=h, v=v, ear=ear)
