"""Калибровка взгляда по сетке экранных точек (в приложении — 5×4).

Модель: локальная интерполяция IDW (inverse distance weighting) в
4-мерном пространстве признаков (h, v, nh, nv):
  h, v   — положение центра радужки в глазу (0..1);
  nh, nv — положение кончика носа в кадре (0..1) — компенсация движения
           головы: если голова едет, признаки nh/nv меняются, и модель
           может это учесть.

IDW устойчивее глобального полинома к шуму веб-камеры и «плывущим»
сэмплам. fit возвращает диагностику Leave-One-Out; приложение отдельно
оценивает свежие проверочные сэмплы до их слияния с обучающими.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Порог «активности» признака: если разброс по точкам меньше — признак
# не участвует в расстояниях (например, старые файлы калибровки без nh/nv)
_ACTIVE_STD = 0.005
_IDW_EPS2 = 4e-4  # (0.02)² — сглаживание весов у совпадающих точек


@dataclass
class CalPoint:
    sx: float
    sy: float
    samples: list = field(default_factory=list)  # [(h, v, nh, nv), ...]
    role: str = "fit"     # "fit" — сбор; "val" — проверка (для диагностики)

    def median_feat(self) -> tuple[float, float, float, float]:
        arr = np.asarray(self.samples, dtype=float)
        med = np.median(arr, axis=0)
        return float(med[0]), float(med[1]), float(med[2]), float(med[3])


@dataclass
class CalStats:
    mean_err_px: float       # средняя ошибка Leave-One-Out
    max_err_px: float
    loo_hit_rate: float      # доля попаданий в зону допуска
    tol_px: tuple[float, float]
    n_samples: int
    loo_errs: list = field(default_factory=list)  # ошибка по каждой точке, px

    def as_text(self) -> str:
        pct = 100 * self.loo_hit_rate
        verdict = "≥ 85% — порог достигнут ✓" if pct >= 85 else "< 85% — ниже порога ✗"
        per_point = ", ".join(f"{e:.0f}" for e in self.loo_errs)
        return (
            f"Средняя ошибка: {self.mean_err_px:.0f} px "
            f"(макс {self.max_err_px:.0f} px)\n"
            f"Точность: {pct:.0f}% {verdict}\n"
            f"Зона допуска: ±{self.tol_px[0]:.0f} × ±{self.tol_px[1]:.0f} px\n"
            f"Ошибка по точкам, px: {per_point}\n"
            f"Сэмплов: {self.n_samples}"
        )


class GazeCalibrator:
    """Сбор точек калибровки, обучение IDW-модели и предсказание экрана."""

    def __init__(self, screen_w: int, screen_h: int, tol_frac: float = 0.07) -> None:
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)
        self.tol = (tol_frac * self.screen_w, tol_frac * self.screen_h)
        self.idw_power = 1.5             # степень для d²; эквивалент расстоянию^-3
        self.format_version = 2          # версия формата файла (2 = IDW + nh/nv)
        self.points: list[CalPoint] = []
        self._open: CalPoint | None = None
        self._feats: np.ndarray | None = None    # (N, 4) медианные признаки
        self._targets: np.ndarray | None = None  # (N, 2) координаты точек
        self._scale: np.ndarray | None = None    # (4,) масштаб признаков
        self._active: np.ndarray | None = None   # (4,) какие признаки активны
        self.stats: CalStats | None = None

    def set_screen(self, w: int, h: int) -> None:
        """Обновить размер экрана (окно становится fullscreen уже после создания)."""
        self.screen_w = int(w)
        self.screen_h = int(h)
        self.tol = (0.07 * self.screen_w, 0.07 * self.screen_h)

    # --- Сбор --------------------------------------------------------------
    @property
    def is_fitting(self) -> bool:
        return self._open is not None

    @property
    def is_trained(self) -> bool:
        return self._feats is not None and len(self.points) >= 6

    @property
    def n_points(self) -> int:
        return len(self.points)

    def start_point(self, sx: float, sy: float) -> None:
        self._open = CalPoint(float(sx), float(sy))

    def add_sample(self, h: float, v: float, nh: float = 0.5, nv: float = 0.5) -> None:
        if self._open is not None:
            self._open.samples.append((float(h), float(v), float(nh), float(nv)))

    @property
    def current_samples(self) -> int:
        return len(self._open.samples) if self._open else 0

    def end_point(self) -> bool:
        """Завершает точку. True — точка засчитана (≥5 сэмплов)."""
        if self._open is None:
            return False
        ok = len(self._open.samples) >= 5
        if ok:
            self.points.append(self._open)
        self._open = None
        return ok

    def clear(self) -> None:
        self.points = []
        self._open = None
        self._feats = self._targets = self._scale = self._active = None
        self.stats = None

    def merge_val_points(
        self, items: list[tuple[list[tuple[float, ...]], float, float]]
    ) -> None:
        """Сливает проверочные сэмплы в модель (роль «val») — уточнение после
        валидации: опорные якоря становятся свежее, точность использования растёт."""
        for samples, sx, sy in items:
            self.points.append(
                CalPoint(float(sx), float(sy), [tuple(s) for s in samples], role="val")
            )
        self._rehydrate()

    # --- Модель (IDW) --------------------------------------------------------
    def _rehydrate(self) -> None:
        """Собирает массивы признаков/целей из точек (после fit или load)."""
        if len(self.points) < 6:
            self._feats = None
            return
        feats = np.asarray([p.median_feat() for p in self.points], dtype=float)
        targets = np.asarray([[p.sx, p.sy] for p in self.points], dtype=float)
        std = feats.std(axis=0)
        active = std > _ACTIVE_STD
        active[0] = active[1] = True          # h, v активны всегда
        scale = np.where(active, np.maximum(std, 0.01), 1.0)
        self._feats, self._targets = feats, targets
        self._scale, self._active = scale, active

    def fit(self) -> CalStats:
        if len(self.points) < 6:
            raise ValueError(f"нужно ≥6 точек калибровки, собрано {len(self.points)}")
        self._rehydrate()
        self.stats = self._evaluate()
        return self.stats

    def _idw(self, query: np.ndarray, exclude: int | None = None) -> tuple[float, float]:
        """Предсказание (x, y) методом обратного расстояния."""
        assert self._feats is not None and self._scale is not None
        feats, targets = self._feats, self._targets
        if exclude is not None:
            mask = np.ones(len(feats), dtype=bool)
            mask[exclude] = False
            feats, targets = feats[mask], targets[mask]
        delta = feats - query
        delta[:, ~self._active] = 0.0          # неактивные признаки игнорируем
        d2 = np.sum((delta / self._scale) ** 2, axis=1)
        # На плотной сетке p=1.5 смягчает притяжение к ближайшему якорю.
        # Здесь p — степень КВАДРАТА расстояния, а не самого расстояния.
        w = 1.0 / (d2 + _IDW_EPS2) ** self.idw_power
        xy = (w[:, None] * targets).sum(axis=0) / w.sum()
        return float(xy[0]), float(xy[1])

    def predict(self, h: float, v: float, nh: float = 0.5, nv: float = 0.5) -> tuple[float, float] | None:
        """Координаты на экране (пиксели). None — модель не обучена."""
        if not self.is_trained:
            return None
        x, y = self._idw(np.asarray([h, v, nh, nv], dtype=float))
        x = min(max(x, 0.0), self.screen_w - 1.0)
        y = min(max(y, 0.0), self.screen_h - 1.0)
        return x, y

    def evaluate_validation(
        self, pairs: list[tuple[tuple[float, ...], float, float]]
    ) -> CalStats:
        """Оценка на независимых сэмплах: [(медианный признак4, sx, sy), ...].

        Именно такая проверка честна для локальной интерполяции IDW:
        свежий взгляд на точку (в т.ч. промежуточную) → куда попал курсор.
        """
        if not pairs:
            raise ValueError("нет данных для проверки")
        errs: list[float] = []
        hits = 0
        for feat, sx, sy in pairs:
            p = self.predict(*feat)
            if p is None:
                raise ValueError("модель не обучена")
            dx = abs(p[0] - sx)
            dy = abs(p[1] - sy)
            errs.append(float(np.hypot(dx, dy)))
            if dx <= self.tol[0] and dy <= self.tol[1]:
                hits += 1
        n = len(pairs)
        return CalStats(
            mean_err_px=float(np.mean(errs)),
            max_err_px=float(np.max(errs)),
            loo_hit_rate=hits / n,
            tol_px=self.tol,
            n_samples=n,
            loo_errs=[round(e, 1) for e in errs],
        )

    def _evaluate(self) -> CalStats:
        """Leave-One-Out: для каждой точки предсказание по остальным N−1."""
        n = len(self.points)
        errs: list[float] = []
        hits = 0
        for i in range(n):
            q = np.asarray(self.points[i].median_feat(), dtype=float)
            x, y = self._idw(q, exclude=i)
            dx = abs(x - self.points[i].sx)
            dy = abs(y - self.points[i].sy)
            errs.append(float(np.hypot(dx, dy)))
            if dx <= self.tol[0] and dy <= self.tol[1]:
                hits += 1
        return CalStats(
            mean_err_px=float(np.mean(errs)),
            max_err_px=float(np.max(errs)),
            loo_hit_rate=hits / n,
            tol_px=self.tol,
            n_samples=sum(len(p.samples) for p in self.points),
            loo_errs=[round(e, 1) for e in errs],
        )

    # --- JSON ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": 2,
            "model": "idw4",
            "idw_power": self.idw_power,
            "screen": [self.screen_w, self.screen_h],
            "tol_frac": self.tol[0] / self.screen_w,
            "stats": None if self.stats is None else {
                "mean_err_px": self.stats.mean_err_px,
                "max_err_px": self.stats.max_err_px,
                "loo_hit_rate": self.stats.loo_hit_rate,
                "tol_px": list(self.stats.tol_px),
                "n_samples": self.stats.n_samples,
                "loo_errs": self.stats.loo_errs,
            },
            "points": [
                {
                    "sx": p.sx,
                    "sy": p.sy,
                    "role": p.role,
                    "samples": [list(s) for s in p.samples],
                }
                for p in self.points
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GazeCalibrator":
        w, h = d["screen"]
        cal = cls(w, h, tol_frac=d.get("tol_frac", 0.07))
        cal.format_version = int(d.get("version", 1))
        # Старые JSON без поля сохраняют прежнее поведение p=2.
        cal.idw_power = float(d.get("idw_power", 2.0))
        if not np.isfinite(cal.idw_power) or cal.idw_power <= 0:
            raise ValueError("idw_power должен быть конечным положительным числом")
        for p in d.get("points", []):
            samples = []
            for s in p.get("samples", []):
                s = list(s)
                if len(s) == 2:      # старый формат (только h, v)
                    s = s + [0.5, 0.5]
                samples.append(tuple(s[:4]))
            cal.points.append(
                CalPoint(p["sx"], p["sy"], samples, role=p.get("role", "fit"))
            )
        cal._rehydrate()
        st = d.get("stats")
        if st:
            cal.stats = CalStats(
                mean_err_px=st["mean_err_px"],
                max_err_px=st["max_err_px"],
                loo_hit_rate=st["loo_hit_rate"],
                tol_px=tuple(st["tol_px"]),
                n_samples=st["n_samples"],
                loo_errs=st.get("loo_errs", []),
            )
        return cal

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "GazeCalibrator | None":
        p = Path(path)
        if not p.exists():
            return None
        try:
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None
