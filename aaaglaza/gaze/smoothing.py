"""Фильтры сглаживания координат взгляда.

- EMASmoother — простое экспоненциальное сглаживание признаков (h, v, ...).
  Используется при сборе калибровки: там нужна предсказуемость, а не скорость.
- OneEuroSmoother — фильтр One Euro (Casiez et al., CHI 2012) для КООРДИНАТ
  КУРСОРА. В отличие от EMA он адаптивен: на медленной фиксации сильно
  сглаживает (курсор не дрожит, шкала удержания не сбрасывается), а на быстром
  переводе взгляда почти не тормозит. Именно это нужно экранной клавиатуре:
  EMA при малом alpha «плывёт», при большом — дрожит.

Спринт 3 ТЗ (Калман / One Euro) закрыт этим фильтром.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EMASmoother:
    """Сглаживание EMA: y_t = α·x_t + (1−α)·y_{t−1}.

    α ∈ (0, 1]: чем больше — тем отзывчивее, но шумнее.
    α ≈ 0.35 — хороший компромисс для признаков взгляда; α = 1 — без сглаживания.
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


def _alpha(cutoff: float, dt: float) -> float:
    """Коэффициент сглаживания для частоты среза cutoff (Гц) и шага dt (с)."""
    if cutoff <= 0.0 or dt <= 0.0:
        return 1.0
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class _LowPass:
    """Однополюсный фильтр нижних частот с адаптивным коэффициентом."""

    __slots__ = ("_y",)

    def __init__(self) -> None:
        self._y: float | None = None

    def __call__(self, x: float, alpha: float) -> float:
        if self._y is None:
            self._y = x
        else:
            self._y = alpha * x + (1.0 - alpha) * self._y
        return self._y

    def reset(self) -> None:
        self._y = None


class OneEuroSmoother:
    """One Euro для 2D-координат курсора (пиксели).

    mincutoff — частота среза при нулевой скорости (меньше → стабильнее на
        фиксации, больше → меньше запаздывание);
    beta — насколько среза возрастает со скоростью (в 1/px): больше → курсор
        быстрее «догоняет» при переводе взгляда;
    dcutoff — срез фильтра производной.

    Значения по умолчанию подобраны под экранный курсор в пикселях: при
    фиксации дрожание гасится, при переводе через пол-экрана задержка
    не превышает ~1–2 кадров.
    """

    def __init__(
        self,
        mincutoff: float = 1.2,
        beta: float = 0.005,
        dcutoff: float = 1.0,
    ) -> None:
        self.mincutoff = float(mincutoff)
        self.beta = float(beta)
        self.dcutoff = float(dcutoff)
        self._x = _LowPass()
        self._y = _LowPass()
        self._dx = _LowPass()
        self._dy = _LowPass()
        self._prev: tuple[float, float] | None = None

    def update(self, x: float, y: float, dt: float) -> tuple[float, float]:
        """Возвращает сглаженную точку; dt — время с прошлого вызова (с)."""
        dt = float(dt) if dt and dt > 0 else 1.0 / 60.0
        if self._prev is None:
            self._prev = (float(x), float(y))
            return float(x), float(y)

        # Оценка скорости (производная) со своим сглаживанием
        dx = (float(x) - self._prev[0]) / dt
        dy = (float(y) - self._prev[1]) / dt
        ad = _alpha(self.dcutoff, dt)
        dx_s = self._dx(dx, ad)
        dy_s = self._dy(dy, ad)

        # Частота среза растёт со скоростью → быстрый перевод взгляда не тормозит
        speed = math.hypot(dx_s, dy_s)
        cutoff = self.mincutoff + self.beta * speed
        a = _alpha(cutoff, dt)

        xs = self._x(float(x), a)
        ys = self._y(float(y), a)
        self._prev = (float(x), float(y))
        return xs, ys

    def reset(self) -> None:
        self._x.reset()
        self._y.reset()
        self._dx.reset()
        self._dy.reset()
        self._prev = None


class CursorStabilizer:
    """Медиана координат курсора за последнее окно времени.

    У веб-камеры шум признаков между кадрами даёт скачки курсора в десятки
    пикселей (модель чувствительна: ~8000 px на единицу h). One Euro гасит
    дрожание, но одиночные выбросы проскакивают. Медиана по нескольким кадрам
    выбросы убирает полностью и при этом не «плывёт» на переводе взгляда так,
    как это делает сильное EMA: окно короткое, задержка — половина окна.

    Окно задаётся во времени, а не в кадрах, чтобы не зависеть от FPS.
    """

    def __init__(self, window_s: float = 0.45) -> None:
        self.window_s = float(window_s)
        self._buf: list[tuple[float, float, float]] = []   # (t, x, y)
        self._t = 0.0

    def update(self, x: float, y: float, dt: float) -> tuple[float, float]:
        self._t += max(float(dt), 1e-3)
        self._buf.append((self._t, float(x), float(y)))
        # окно: не меньше 3 точек и не старше window_s
        while len(self._buf) > 3 and self._t - self._buf[0][0] > self.window_s:
            self._buf.pop(0)
        xs = [p[1] for p in self._buf]
        ys = [p[2] for p in self._buf]
        return float(np.median(xs)), float(np.median(ys))

    def reset(self) -> None:
        self._buf.clear()
        self._t = 0.0
