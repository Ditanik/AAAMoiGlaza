"""Калибровка взгляда: ridge-полином 2-го порядка в нормированных признаках.

Почему не IDW (inverse distance weighting), который был здесь раньше.
IDW возвращает x = Σ wᵢ·tᵢ / Σ wᵢ при wᵢ > 0, то есть ВЫПУКЛУЮ комбинацию
координат якорей. Выпуклая комбинация не может выйти за выпуклую оболочку
якорей, поэтому при сетке с отступом 10% от краёв курсор физически не
достигал внешних 10% экрана — а там стоят клавиши «й», «ф», «я», «⌫», «1»,
«!» и «Удерж +». Это свойство метода, а не настройка: ни степень p, ни
плотность сетки его не убирают.

Здесь модель параметрическая и поэтому экстраполирует за оболочку:

    z  = (f − μ) / σ                       — признаки h, v, nh, nv
    b(z) = [1, h, v, h², h·v, v², h³, h²·v, h·v², v³, (nh), (nv)]
    x̂, ŷ = b(z)·C + (W/2, H/2)

Степень 3, а не 2, — не произвол: радужка в глазной щели насыщается к краям
(глаз нельзя отклонить бесконечно), поэтому связь «положение радужки →
координата экрана» нелинейна по типу обратного гиперболического тангенса.
На синтетическом профиле с насыщением квадратичная модель даёт среднюю
ошибку ~108 px и 23 недостижимые клавиши из 57, кубическая — ~29 px и ни
одной недостижимой. Четвёртая степень выигрыша уже не даёт.

Коэффициенты C находятся ridge-регрессией: λ подбирается по GCV
(обобщённая кросс-валидация) на сетке, что даёт устойчивость к шуму
веб-камеры при 20–24 точках калибровки. Ошибка Leave-One-Out считается
точно через диагональ матрицы влияния H (без повторных обучений).

Формат JSON — версия 5. Файлы версий 1–4 несовместимы: у них другая модель
(IDW без экстраполяции), другая геометрия целей и/или другая шкала вертикали,
поэтому после обновления требуется пройти калибровку заново.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Признак считается «активным», если его разброс по точкам больше этого порога.
# nh/nv (кончик носа) при неподвижной голове почти не меняются — тогда их
# столбцы в базисе не нужны.
_ACTIVE_STD = 0.005

# Ограничение нормированных признаков при предсказании: не даём полиному
# улететь в бесконечность на мусорных значениях (мигание, потеря лица) и
# при уходе позы далеко за диапазон калибровки. За пределами ±3σ кубическая
# модель разлетается, поэтому лучше «замереть», чем выдать мусор.
_Z_CLAMP = 3.0

# Минимальный масштаб признака. Если разброс признака по калибровке крошечный
# (у вертикали бывает 0.01 при диапазоне экрана 1440 px), нормировка на такой
# сигма делает z огромным: любое микродвижение глаза упирается в _Z_CLAMP, и
# предсказание насыщается в край экрана («приходится смотреть выше»).
# Пол делает шкалу разумной: 0.02 — примерно 2% кадра.
_MIN_SIGMA = 0.02

# Сетка λ для GCV (в единицах следа AᵀA).
_LAMBDA_GRID = np.logspace(-6, 1, 15)

MODEL_NAME = "poly2ridge"
# Версия формата файла калибровки.
# 1 — полином без nh/nv; 2 — IDW + nh/nv (цели могли быть смещены по вертикали,
# потому что рисовались в координатах виджета, а не окна); 3 — геометрия
# калибровки исправлена; 4 — вертикальный признак от линии уголков глаза;
# 5 — модель ridge-полином (экстраполирует за оболочку якорей).
# Файлы версий <5 использовать нельзя.
FORMAT_VERSION = 5
# Минимальное число точек, при котором модель имеет смысл
MIN_POINTS = 6


@dataclass
class CalPoint:
    """Одна калибровочная цель и собранные на ней сэмплы признаков."""

    sx: float
    sy: float
    samples: list = field(default_factory=list)  # [(h, v, nh, nv), ...]
    role: str = "fit"     # "fit" — сбор; "val" — проверка

    def median_feat(self) -> tuple[float, float, float, float]:
        arr = np.asarray(self.samples, dtype=float)
        med = np.median(arr, axis=0)
        return float(med[0]), float(med[1]), float(med[2]), float(med[3])


@dataclass
class CalStats:
    """Результат оценки точности."""

    mean_err_px: float
    max_err_px: float
    loo_hit_rate: float          # доля попаданий в зону допуска (0..1)
    tol_px: tuple[float, float]
    n_samples: int
    loo_errs: list = field(default_factory=list)
    kind: str = "loo"            # "loo" — по точкам обучения; "val" — по проверке
    key_hit_rate: float | None = None   # доля попаданий в прямоугольники клавиш

    def as_text(self) -> str:
        pct = 100 * self.loo_hit_rate
        verdict = "≥ 85% — порог достигнут ✓" if pct >= 85 else "< 85% — ниже порога ✗"
        title = {
            "loo": "Leave-One-Out",
            "val": "проверка",
            "keys": "попадание в клавиши",
        }.get(self.kind, self.kind)
        per_point = ", ".join(f"{e:.0f}" for e in self.loo_errs)
        lines = [
            f"[{title}] Средняя ошибка: {self.mean_err_px:.0f} px "
            f"(макс {self.max_err_px:.0f} px)",
            f"Точность: {pct:.0f}% {verdict}",
            f"Зона допуска: ±{self.tol_px[0]:.0f} × ±{self.tol_px[1]:.0f} px",
        ]
        if self.key_hit_rate is not None:
            lines.insert(2, f"Попадание в клавиши: {100 * self.key_hit_rate:.0f}%")
        if per_point:
            lines.append(f"Ошибка по точкам, px: {per_point}")
        lines.append(f"Сэмплов: {self.n_samples}")
        return "\n".join(lines)


class GazeCalibrator:
    """Сбор точек, обучение модели взгляда и предсказание координат экрана."""

    format_version = FORMAT_VERSION
    model = MODEL_NAME

    def __init__(self, screen_w: int, screen_h: int, tol_frac: float = 0.07) -> None:
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)
        self.tol = (tol_frac * self.screen_w, tol_frac * self.screen_h)
        self.points: list[CalPoint] = []
        self._open: CalPoint | None = None

        # Модель
        self.terms: list[str] = []
        self.coef: np.ndarray | None = None      # (2, K) — x и y
        self.mu: np.ndarray | None = None        # (4,)
        self.sigma: np.ndarray | None = None     # (4,)
        self.active: np.ndarray | None = None    # (4,) bool
        self.ridge_lambda: float = 0.0

        self.stats: CalStats | None = None        # гейт (валидация до слияния)
        self.stats_final: CalStats | None = None  # LOO итоговой модели

    # --- Экран --------------------------------------------------------------
    def set_screen(self, w: int, h: int) -> None:
        """Обновить размер экрана (окно становится fullscreen уже после создания)."""
        self.screen_w = int(w)
        self.screen_h = int(h)
        self.tol = (0.07 * self.screen_w, 0.07 * self.screen_h)

    # --- Сбор ---------------------------------------------------------------
    @property
    def is_fitting(self) -> bool:
        return self._open is not None

    @property
    def is_trained(self) -> bool:
        return self.coef is not None and len(self.points) >= MIN_POINTS

    @property
    def n_points(self) -> int:
        return len(self.points)

    @property
    def current_samples(self) -> int:
        return len(self._open.samples) if self._open else 0

    def start_point(self, sx: float, sy: float) -> None:
        self._open = CalPoint(float(sx), float(sy))

    def add_sample(self, h: float, v: float, nh: float = 0.5, nv: float = 0.5) -> None:
        if self._open is not None:
            self._open.samples.append((float(h), float(v), float(nh), float(nv)))

    def end_point(self, min_samples: int = 5) -> bool:
        """Завершает точку. True — точка засчитана (≥min_samples сэмплов)."""
        if self._open is None:
            return False
        ok = len(self._open.samples) >= min_samples
        if ok:
            self.points.append(self._open)
        self._open = None
        return ok

    def clear(self) -> None:
        self.points = []
        self._open = None
        self.coef = None
        self.mu = self.sigma = self.active = None
        self.terms = []
        self.stats = None
        self.stats_final = None

    def merge_val_points(
        self, items: list[tuple[list[tuple[float, ...]], float, float]]
    ) -> int:
        """Добавляет проверочные сэмплы как отдельные якоря (роль «val») и
        ПЕРЕОБУЧАЕТ модель. Гейт-статистика (self.stats) не перезаписывается:
        она честно измерена до слияния, а результат слияния — stats_final.

        Якоря, которые сильно расходятся с уже обученной моделью, НЕ сливаются:
        при проверке человек иногда смотрит мимо цели (устал, моргнул, отвлёкся),
        и такой якорь тянет модель в сторону — именно так появлялось
        систематическое смещение курсора. Возвращает число принятых якорей.
        """
        limit = 1.6 * float(np.hypot(*self.tol))
        accepted = 0
        for samples, sx, sy in items:
            feats = np.asarray(samples, dtype=float)
            if feats.size and self.is_trained:
                med = np.median(feats, axis=0)
                pred = self.predict(*tuple(float(x) for x in med))
                if pred is not None and float(
                    np.hypot(pred[0] - sx, pred[1] - sy)
                ) > limit:
                    continue          # выброс проверки — не портим модель
            # повторный замер той же цели объединяем с её якорем: два визита
            # усредняются, шум якоря падает, модель не «двоится»
            same = None
            for q in self.points:
                if abs(q.sx - sx) < 30 and abs(q.sy - sy) < 30:
                    same = q
                    break
            if same is not None:
                same.samples.extend(tuple(s) for s in samples)
            else:
                self.points.append(
                    CalPoint(float(sx), float(sy),
                             [tuple(s) for s in samples], role="val")
                )
            accepted += 1
        if len(self.points) >= MIN_POINTS:
            self._fit_model()
            self.stats_final = self._evaluate()
        return accepted

    # --- Базис и модель -----------------------------------------------------
    def _prepare(self) -> np.ndarray:
        """Считает μ/σ/активность признаков и набор термов базиса."""
        feats = np.asarray([p.median_feat() for p in self.points], dtype=float)
        std = feats.std(axis=0)
        active = std > _ACTIVE_STD
        active[0] = active[1] = True          # h, v активны всегда
        self.mu = feats.mean(axis=0)
        self.sigma = np.where(active, np.maximum(std, _MIN_SIGMA), 1.0)
        self.active = active
        self.terms = ["1", "h", "v", "hh", "hv", "vv", "hhh", "hhv", "hvv", "vvv"]
        if active[2]:
            self.terms.append("nh")
        if active[3]:
            self.terms.append("nv")
        return feats

    def _basis(self, feats_norm: np.ndarray) -> np.ndarray:
        """Матрица базиса (N, K) для уже нормированных признаков."""
        h, v, nh, nv = feats_norm[:, 0], feats_norm[:, 1], feats_norm[:, 2], feats_norm[:, 3]
        cols = {
            "1": np.ones_like(h), "h": h, "v": v, "nh": nh, "nv": nv,
            "hh": h * h, "hv": h * v, "vv": v * v,
            "hhh": h * h * h, "hhv": h * h * v, "hvv": h * v * v, "vvv": v * v * v,
        }
        return np.stack([cols[t] for t in self.terms], axis=1)

    def _normalize(self, feats: np.ndarray) -> np.ndarray:
        assert self.mu is not None and self.sigma is not None
        z = (feats - self.mu) / self.sigma
        return np.clip(z, -_Z_CLAMP, _Z_CLAMP)

    def _fit_model(self) -> None:
        """Ridge-регрессия с выбором λ по GCV. Штраф не применяется к свободному
        члену; цели центрируются, чтобы свободный член не «раздувался»."""
        assert len(self.points) >= MIN_POINTS, "мало точек для обучения"
        feats = self._prepare()
        z = self._normalize(feats)
        A = self._basis(z)
        y = np.asarray([[p.sx, p.sy] for p in self.points], dtype=float)
        y_center = y.mean(axis=0)
        yc = y - y_center

        # Собственные числа AᵀA — нужны, чтобы λ не зависела от масштаба данных.
        gram = A.T @ A
        scale = max(float(np.trace(gram)) / len(self.terms), 1e-9)

        best = None
        n = len(A)
        for lam in _LAMBDA_GRID * scale:
            pen = np.eye(len(self.terms)) * lam
            pen[0, 0] = 0.0                       # не штрафуем свободный член
            try:
                inv = np.linalg.inv(gram + pen)
            except np.linalg.LinAlgError:
                continue
            coef = inv @ (A.T @ yc)
            resid = A @ coef - yc
            rss = float(np.sum(resid ** 2))
            h_ii = np.einsum("ij,jk,ik->i", A, inv, A)
            denom = max(1e-9, (1.0 - float(np.mean(h_ii))) ** 2)
            gcv = rss / n / denom
            if best is None or gcv < best[0]:
                best = (gcv, lam, coef)

        if best is None:                          # вырожденный случай
            best = (0.0, scale * 1e-3, np.linalg.pinv(gram) @ (A.T @ yc))

        _, self.ridge_lambda, self.coef = best
        # Возвращаем центрирование: свободный член отвечает за центр экрана
        self.coef[0] = self.coef[0] + y_center

    def fit(self) -> CalStats:
        """Обучает модель и возвращает Leave-One-Out статистику по точкам."""
        if len(self.points) < MIN_POINTS:
            raise ValueError(
                f"нужно ≥{MIN_POINTS} точек калибровки, собрано {len(self.points)}"
            )
        self._fit_model()
        self.stats = self._evaluate()
        self.stats_final = self.stats
        return self.stats

    # --- Предсказание -------------------------------------------------------
    def _predict_raw(self, feat: tuple[float, float, float, float]) -> tuple[float, float]:
        assert self.coef is not None and self.mu is not None
        z = self._normalize(np.asarray([feat], dtype=float))
        b = self._basis(z)[0]
        xy = b @ self.coef              # (K,) @ (K, 2) -> (2,)
        return float(xy[0]), float(xy[1])

    def predict(
        self, h: float, v: float, nh: float = 0.5, nv: float = 0.5
    ) -> tuple[float, float] | None:
        """Координаты на экране (пиксели) или None, если модель не обучена."""
        if not self.is_trained:
            return None
        x, y = self._predict_raw((h, v, nh, nv))
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        x = min(max(x, 0.0), self.screen_w - 1.0)
        y = min(max(y, 0.0), self.screen_h - 1.0)
        return x, y

    def span(self) -> tuple[float, float, float, float]:
        """Диапазон предсказаний по всем собранным сэмплам.

        Нужен для диагностики: убедиться, что модель покрывает весь экран
        (а не только внутренний прямоугольник, как IDW).
        """
        if not self.is_trained or not self.points:
            return (0.0, 0.0, float(self.screen_w), float(self.screen_h))
        xs, ys = [], []
        for p in self.points:
            for s in p.samples:
                x, y = self._predict_raw(tuple(s[:4]))  # type: ignore[arg-type]
                if np.isfinite(x) and np.isfinite(y):
                    xs.append(x)
                    ys.append(y)
        if not xs:
            return (0.0, 0.0, float(self.screen_w), float(self.screen_h))
        return (min(xs), min(ys), max(xs), max(ys))

    # --- Оценка -------------------------------------------------------------
    def evaluate_validation(
        self, pairs: list[tuple[tuple[float, ...], float, float]]
    ) -> CalStats:
        """Оценка на независимых свежих сэмплах: [(медианный признак4, sx, sy)].

        Честна только если модель обучена БЕЗ этих сэмплов (так и делает
        приложение: fit на сборе → проверка → слияние).
        """
        if not pairs:
            raise ValueError("нет данных для проверки")
        if not self.is_trained:
            raise ValueError("модель не обучена")
        errs, hits = [], 0
        for feat, sx, sy in pairs:
            p = self.predict(*feat)  # type: ignore[misc]
            if p is None:
                raise ValueError("модель не обучена")
            dx, dy = abs(p[0] - sx), abs(p[1] - sy)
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
            kind="val",
        )

    def _evaluate(self) -> CalStats:
        """Leave-One-Out через диагональ матрицы влияния (точно для ridge).

        Для ridge LOO-остаток равен r_i / (1 − H_ii), что избавляет от N
        повторных обучений и даёт тот же результат.
        """
        feats = np.asarray([p.median_feat() for p in self.points], dtype=float)
        z = self._normalize(feats)
        A = self._basis(z)
        y = np.asarray([[p.sx, p.sy] for p in self.points], dtype=float)
        assert self.coef is not None
        gram = A.T @ A
        pen = np.eye(len(self.terms)) * self.ridge_lambda
        pen[0, 0] = 0.0
        try:
            inv = np.linalg.inv(gram + pen)
        except np.linalg.LinAlgError:
            inv = np.linalg.pinv(gram + pen)
        # h_ii — диагональ матрицы влияния H = A(AᵀA+Λ)⁻¹Aᵀ
        h_ii = np.einsum("ij,jk,ik->i", A, inv, A)
        resid = y - A @ self.coef
        errs, hits = [], 0
        for i, p in enumerate(self.points):
            # LOO-остаток: e_i / (1 − h_ii); ошибка по каждой оси делится на один
            # и тот же множитель, потому что матрица A общая для x и y.
            denom = max(1e-6, 1.0 - float(h_ii[i]))
            dx = abs(float(resid[i, 0])) / denom
            dy = abs(float(resid[i, 1])) / denom
            errs.append(float(np.hypot(dx, dy)))
            if dx <= self.tol[0] and dy <= self.tol[1]:
                hits += 1
        n = len(self.points)
        return CalStats(
            mean_err_px=float(np.mean(errs)),
            max_err_px=float(np.max(errs)),
            loo_hit_rate=hits / n,
            tol_px=self.tol,
            n_samples=sum(len(p.samples) for p in self.points),
            loo_errs=[round(e, 1) for e in errs],
            kind="loo",
        )

    # --- Оценка попадания в клавиши -----------------------------------------
    def evaluate_key_targets(
        self,
        samples: list[tuple[list[tuple[float, ...]], dict]],
    ) -> CalStats:
        """Оценка «попал ли курсор в нужную клавишу» — то, что требует ФТ-2.

        samples: [(сырые сэмплы взгляда, прямоугольник клавиши)]
        прямоугольник: {"x","y","w","h"} в пикселях экрана.

        Считается по средней точке взгляда на цели: попал — если предсказанная
        координата лежит внутри прямоугольника клавиши. Это строже, чем
        допуск ±7% экрана, потому что прямоугольник — реальная клавиша.
        """
        if not samples:
            raise ValueError("нет данных для проверки клавиш")
        if not self.is_trained:
            raise ValueError("модель не обучена")
        errs, hits, centers = [], 0, []
        for s, rect in samples:
            med = np.median(np.asarray(s, dtype=float), axis=0)
            p = self.predict(*tuple(float(x) for x in med))
            if p is None:
                raise ValueError("модель не обучена")
            cx = rect["x"] + rect["w"] / 2
            cy = rect["y"] + rect["h"] / 2
            errs.append(float(np.hypot(p[0] - cx, p[1] - cy)))
            centers.append((p[0] - cx, p[1] - cy))
            if (rect["x"] <= p[0] <= rect["x"] + rect["w"]
                    and rect["y"] <= p[1] <= rect["y"] + rect["h"]):
                hits += 1
        n = len(samples)
        return CalStats(
            mean_err_px=float(np.mean(errs)),
            max_err_px=float(np.max(errs)),
            loo_hit_rate=hits / n,
            tol_px=self.tol,
            n_samples=n,
            loo_errs=[round(e, 1) for e in errs],
            kind="keys",
            key_hit_rate=hits / n,
        )

    # --- JSON ---------------------------------------------------------------
    def to_dict(self) -> dict:
        def stats_dict(s: CalStats | None) -> dict | None:
            if s is None:
                return None
            return {
                "kind": s.kind,
                "mean_err_px": s.mean_err_px,
                "max_err_px": s.max_err_px,
                "hit_rate": s.loo_hit_rate,
                "tol_px": list(s.tol_px),
                "n_samples": s.n_samples,
                "loo_errs": s.loo_errs,
            }

        return {
            "version": FORMAT_VERSION,
            "model": MODEL_NAME,
            "features": [
                "h_ratio", "v_ratio", "nose_norm_x", "nose_norm_y",
            ],
            "screen": [self.screen_w, self.screen_h],
            "tol_frac": self.tol[0] / max(self.screen_w, 1),
            "ridge_lambda": self.ridge_lambda,
            "terms": self.terms,
            "mu": None if self.mu is None else self.mu.tolist(),
            "sigma": None if self.sigma is None else self.sigma.tolist(),
            "active": None if self.active is None else self.active.tolist(),
            "coef": None if self.coef is None else self.coef.tolist(),
            "stats": stats_dict(self.stats),
            "stats_final": stats_dict(self.stats_final),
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
        version = int(d.get("version", 1))
        if version < FORMAT_VERSION:
            raise ValueError(
                f"калибровка старого формата (v{version}); изменились признаки "
                f"взгляда — пройдите калибровку заново"
            )
        w, h = d["screen"]
        cal = cls(w, h, tol_frac=d.get("tol_frac", 0.07))
        for p in d.get("points", []):
            samples = []
            for s in p.get("samples", []):
                s = list(s)
                if len(s) < 4:
                    raise ValueError("сэмпл калибровки v3 должен содержать 4 признака")
                samples.append(tuple(float(x) for x in s[:4]))
            cal.points.append(
                CalPoint(float(p["sx"]), float(p["sy"]), samples, role=p.get("role", "fit"))
            )

        if d.get("coef") is not None:
            # Загружаем сохранённую модель как есть — без переобучения.
            cal.terms = list(d["terms"])
            cal.mu = np.asarray(d["mu"], dtype=float)
            cal.sigma = np.asarray(d["sigma"], dtype=float)
            cal.active = np.asarray(d["active"], dtype=bool)
            cal.coef = np.asarray(d["coef"], dtype=float)
            cal.ridge_lambda = float(d.get("ridge_lambda", 0.0))
            if cal.coef.shape != (len(cal.terms), 2):
                raise ValueError("повреждённая калибровка: размер матрицы коэффициентов")
        elif len(cal.points) >= MIN_POINTS:
            cal._fit_model()

        def to_stats(sd: dict | None) -> CalStats | None:
            if not sd:
                return None
            return CalStats(
                mean_err_px=sd["mean_err_px"],
                max_err_px=sd["max_err_px"],
                loo_hit_rate=sd["hit_rate"],
                tol_px=tuple(sd["tol_px"]),
                n_samples=sd["n_samples"],
                loo_errs=sd.get("loo_errs", []),
                kind=sd.get("kind", "loo"),
            )

        cal.stats = to_stats(d.get("stats"))
        cal.stats_final = to_stats(d.get("stats_final"))
        return cal

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    # --- Загрузка с причиной отказа ----------------------------------------
    @classmethod
    def load_info(cls, path: str | Path) -> tuple["GazeCalibrator | None", str]:
        """Загружает калибровку и возвращает (модель|None, причина отказа)."""
        p = Path(path)
        if not p.exists():
            return None, "файла калибровки нет"
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            return None, f"файл калибровки повреждён: {e}"
        try:
            cal = cls.from_dict(d)
        except (KeyError, TypeError, ValueError) as e:
            return None, str(e)
        if not cal.is_trained:
            return None, "в калибровке слишком мало точек"
        return cal, ""

    @classmethod
    def load(cls, path: str | Path) -> "GazeCalibrator | None":
        cal, _ = cls.load_info(path)
        return cal
