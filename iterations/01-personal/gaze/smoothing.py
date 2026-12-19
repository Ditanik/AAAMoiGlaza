"""Фильтры сглаживания координат взгляда.

Спринт 1: EMA (экспоненциальное скользящее среднее) — простой и быстрый.
Спринт 3 (по ТЗ): фильтр Калмана / One Euro — добавим сюда же.

EMASmoother универсален: update(*vals) сглаживает вектор любой размерности
(3 значения: h, v, ear; 5: h, v, ear, nh, nv и т.д.).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EMASmoother:
    """Сглаживание EMA: y_t = α·x_t + (1−α)·y_{t−1}.

    α ∈ (0, 1]: чем больше — тем отзывчивее, но шумнее.
    α ≈ 0.35 — хороший компромисс для взгляда; α = 1 — без сглаживания.
    """

    alpha: float = 0.3
    _state: list | None = field(default=None, repr=False)

    def update(self, *vals: float) -> tuple[float, ...]:
        """Принимает «сырые» значения вектора, возвращает сглаженные."""
        if self._state is None or len(self._state) != len(vals):
            self._state = [float(v) for v in vals]
        else:
            a = self.alpha
            self._state = [a * float(v) + (1 - a) * s for v, s in zip(vals, self._state)]
        return tuple(self._state)

    def reset(self) -> None:
        self._state = None
