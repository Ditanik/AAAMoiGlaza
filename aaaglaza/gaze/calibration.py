"""Калибровка взгляда по сетке экранных точек (в приложении — 5×4).

v3: признаковое пространство 9-мерное:
  h, v      — положение центра радужки в глазу (0..1);
  nh, nv    — положение кончика носа в кадре (0..1);
  yaw, pitch — углы поворота головы из матрицы трансформации (радианы);
  tx, ty, tz — позиция головы (те же единицы MediaPipe, ~ см).

Две модели с автовыбором по Leave-One-Out:
  idw4      — локальная интерполяция IDW (устойчива, но стягивает предсказание
              к центру якорей — края проваливаются);
  gazepose  — ridge-регрессия: квадратичная по взгляду (h, v), линейная по позе
              плюс выборочные взаимодействия (h·yaw, v·pitch, h·tx, v·ty, ...).
              Экстраполирует края и разделяет «глаза смотрят» и «голова едет».

fit() обучает обе, честно сравнивает LOO и выбирает лучшую; имя модели
сохраняется в JSON (version 3). Старые файлы (v1/v2, 2–4 признака) загружаются
с дополнением признаков нулями и работают через IDW.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Порог «активности» признака: если разброс по точкам меньше — признак
# не участвует в расстояниях IDW (например, старые файлы без позы головы)
_ACTIVE_STD = 0.005
_IDW_EPS2 = 4e-4  # (0.02)² — сглаживание весов у совпадающих точек

# Размерность вектора признаков v3: h, v, nh, nv, yaw, pitch, tx, ty, tz
FEAT_DIM = 9
# gazepose имеет 19 параметров — допускается только при заметно большем
# числе якорей, иначе ridge переобучается (норма W улетает в тысячи)
_POSE_MIN_POINTS = 24


def pad_sample(s) -> tuple:
    """Дополняет сэмпл старого формата до 9 признаков нейтральными значениями."""
    s = [float(x) for x in list(s)[:FEAT_DIM]]
    defaults = (0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)  # nh, nv, yaw, pitch, tx, ty, tz
    while len(s) < FEAT_DIM:
        s.append(defaults[len(s) - 2])
    return tuple(s)


@dataclass
class CalPoint:
    sx: float
    sy: float
    samples: list = field(default_factory=list)  # 9-кортежи признаков
    role: str = "fit"     # "fit" — сбор; "val" — проверка (для диагностики)

    def median_feat(self) -> tuple:
        arr = np.asarray([pad_sample(s) for s in self.samples], dtype=float)
        med = np.median(arr, axis=0)
        return tuple(float(x) for x in med)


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


# --- Модель gazepose ----------------------------------------------------------

def _expand_gazepose(Z: np.ndarray) -> np.ndarray:
    """Расширение признаков: квадрат по (h, v), линейно по позе, выборочные
    взаимодействия. Z — стандартизованный массив (N, 9).

    Порядок признаков: h, v, nh, nv, yaw, pitch, tx, ty, tz.
    """
    n = len(Z)
    h, v = Z[:, 0], Z[:, 1]
    cols = [
        np.ones((n, 1)),
        Z,                                   # все 9 линейно
        (h * h)[:, None], (v * v)[:, None], (h * v)[:, None],   # квадрат взгляда
        (h * Z[:, 4])[:, None], (v * Z[:, 5])[:, None],         # h·yaw, v·pitch
        (h * Z[:, 6])[:, None], (v * Z[:, 7])[:, None],         # h·tx, v·ty
        (h * Z[:, 2])[:, None], (v * Z[:, 3])[:, None],         # h·nh, v·nv
    ]
    return np.hstack(cols)


class GazePoseModel:
    """Ridge-регрессия на расширенных признаках с подбором alpha внутренним LOO."""

    GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "GazePoseModel":
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0)
        self.sigma[self.sigma < 1e-6] = 1.0
        Z = (X - self.mu) / self.sigma
        A = _expand_gazepose(Z)
        # стандартизация столбцов расширения (кроме константы)
        self.amu = A.mean(axis=0)
        self.amu[0] = 0.0
        self.asig = A.std(axis=0)
        self.asig[0] = 1.0
        self.asig[self.asig < 1e-9] = 1.0
        A = self._standardize(A)

        best_alpha, best_err = 1.0, np.inf
        n = len(A)
        if n >= 12:
            for a in self.GRID:
                errs = []
                ok = True
                for i in range(n):
                    m = np.ones(n, bool)
                    m[i] = False
                    try:
                        W = self._solve(A[m], Y[m], a)
                        p = (A[i:i + 1] @ W).ravel()
                    except np.linalg.LinAlgError:
                        ok = False
                        break
                    errs.append(float(np.hypot(*(p - Y[i]))))
                if ok:
                    e = float(np.mean(errs))
                    if e < best_err:
                        best_err, best_alpha = e, a
            self.inner_loo = best_err
        else:
            self.inner_loo = None
        self.alpha_used = best_alpha
        self.W = self._solve(A, Y, best_alpha)
        return self

    def _standardize(self, A0: np.ndarray) -> np.ndarray:
        A = (A0 - self.amu) / self.asig
        A[:, 0] = 1.0
        return A

    @staticmethod
    def _solve(A: np.ndarray, Y: np.ndarray, alpha: float) -> np.ndarray:
        n = len(A)
        lam = alpha * n
        reg = np.eye(A.shape[1]) * lam
        reg[0, 0] = 0.0
        return np.linalg.solve(A.T @ A + reg, A.T @ Y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        Z = (x[None, :] - self.mu) / self.sigma
        A = self._standardize(_expand_gazepose(Z))
        return (A @ self.W).ravel()


# --- Основной класс ------------------------------------------------------------

class GazeCalibrator:
    """Сбор точек калибровки, обучение моделей и предсказание экрана."""

    def __init__(self, screen_w: int, screen_h: int, tol_frac: float = 0.07) -> None:
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)
        self.tol = (tol_frac * self.screen_w, tol_frac * self.screen_h)
        self.idw_power = 1.5             # степень для d²; эквивалент расстоянию^-3
        self.format_version = 3          # версия формата файла (3 = gazepose/idw4 + поза)
        self.model_name = "idw4"         # выбранная модель: "gazepose" | "idw4"
        self.points: list[CalPoint] = []
        self._open: CalPoint | None = None
        self._feats: np.ndarray | None = None    # (N, 9) медианные признаки
        self._targets: np.ndarray | None = None  # (N, 2) координаты точек
        self._scale: np.ndarray | None = None    # (9,) масштаб признаков IDW
        self._active: np.ndarray | None = None   # (9,) какие признаки активны
        self._pose_model: GazePoseModel | None = None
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

    def add_sample(self, h: float, v: float, nh: float = 0.5, nv: float = 0.5,
                   yaw: float = 0.0, pitch: float = 0.0,
                   tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> None:
        if self._open is not None:
            self._open.samples.append(
                (float(h), float(v), float(nh), float(nv),
                 float(yaw), float(pitch), float(tx), float(ty), float(tz))
            )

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
        self._pose_model = None
        self.stats = None

    def merge_val_points(
        self, items: list[tuple, ...]
    ) -> None:
        """Сливает проверочные сэмплы в модель (роль «val») — уточнение после
        валидации: опорные якоря становятся свежее, точность использования растёт.
        После слияния якорей перевыбирает модель (gazepose допускается только
        при достаточном числе точек)."""
        for samples, sx, sy in items:
            self.points.append(
                CalPoint(float(sx), float(sy), [tuple(s) for s in samples], role="val")
            )
        self._rehydrate()
        self._select_model()

    def _select_model(self) -> None:
        """Обучает обе модели и выбирает лучшую по Leave-One-Out.

        gazepose рассматривается только при ≥ _POSE_MIN_POINTS якорей.
        """
        if self._feats is None or len(self.points) < 6:
            return
        stats_idw = self._evaluate("idw")
        stats_pose = None
        pose_model = None
        if len(self.points) >= _POSE_MIN_POINTS:
            try:
                pose_model = GazePoseModel().fit(self._feats, self._targets)
                stats_pose = self._evaluate("pose")
            except (np.linalg.LinAlgError, ValueError):
                pose_model = None
                stats_pose = None
        if stats_pose is not None and stats_pose.mean_err_px < stats_idw.mean_err_px:
            self.model_name = "gazepose"
            self._pose_model = pose_model
            self.stats = stats_pose
        else:
            self.model_name = "idw4"
            self._pose_model = None
            self.stats = stats_idw

    # --- Обучение ------------------------------------------------------------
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
        self._select_model()
        return self.stats

    # --- Предсказание --------------------------------------------------------
    def _predict_idw(self, q: np.ndarray, exclude: int | None = None) -> tuple[float, float]:
        feats, targets = self._feats, self._targets
        if exclude is not None:
            mask = np.ones(len(feats), dtype=bool)
            mask[exclude] = False
            feats, targets = feats[mask], targets[mask]
        delta = feats - q
        delta[:, ~self._active] = 0.0          # неактивные признаки игнорируем
        d2 = np.sum((delta / self._scale) ** 2, axis=1)
        # На плотной сетке p=1.5 смягчает притяжение к ближайшему якорю.
        # Здесь p — степень КВАДРАТА расстояния, а не самого расстояния.
        w = 1.0 / (d2 + _IDW_EPS2) ** self.idw_power
        xy = (w[:, None] * targets).sum(axis=0) / w.sum()
        return float(xy[0]), float(xy[1])

    def _predict_pose(self, q: np.ndarray, exclude: int | None = None) -> tuple[float, float]:
        if exclude is not None:
            raise RuntimeError("LOO для gazepose выполняется переобучением в _evaluate")
        if self._pose_model is None:
            raise RuntimeError("модель gazepose не обучена")
        p = self._pose_model.predict(q)
        return float(p[0]), float(p[1])

    def predict(self, h: float, v: float, nh: float = 0.5, nv: float = 0.5,
                yaw: float = 0.0, pitch: float = 0.0,
                tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> tuple[float, float] | None:
        """Координаты на экране (пиксели). None — модель не обучена."""
        if not self.is_trained:
            return None
        q = np.asarray([h, v, nh, nv, yaw, pitch, tx, ty, tz], dtype=float)
        if self.model_name == "gazepose" and self._pose_model is not None:
            x, y = self._predict_pose(q)
        else:
            x, y = self._predict_idw(q)
        x = min(max(x, 0.0), self.screen_w - 1.0)
        y = min(max(y, 0.0), self.screen_h - 1.0)
        return x, y

    def _evaluate(self, predictor: str) -> CalStats:
        """Leave-One-Out: для каждой точки предсказание по остальным N−1.

        predictor — "idw" (исключение точки из якорей) или "pose"
        (переобучение gazepose без точки).
        """
        n = len(self.points)
        errs: list[float] = []
        hits = 0
        for i in range(n):
            q = np.asarray(self.points[i].median_feat(), dtype=float)
            if predictor == "pose":
                # честный LOO: переобучение без точки i
                mask = np.ones(n, dtype=bool)
                mask[i] = False
                model_i = GazePoseModel().fit(self._feats[mask], self._targets[mask])
                p = model_i.predict(q)
                x, y = float(p[0]), float(p[1])
            else:
                x, y = self._predict_idw(q, exclude=i)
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

    def evaluate_validation(
        self, pairs: list[tuple, ...]
    ) -> CalStats:
        """Оценка на независимых сэмплах: [(медианный признак, sx, sy), ...].

        Именно такая проверка честна: свежий взгляд на точку (в т.ч.
        промежуточную) → куда попал курсор.
        """
        if not pairs:
            raise ValueError("нет данных для проверки")
        errs: list[float] = []
        hits = 0
        for feat, sx, sy in pairs:
            q = np.asarray(pad_sample(feat), dtype=float)
            p = self.predict(*q)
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

    # --- JSON ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": 3,
            "model": self.model_name,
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
                    "samples": [list(pad_sample(s)) for s in p.samples],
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
            samples = [pad_sample(s) for s in p.get("samples", [])]
            cal.points.append(
                CalPoint(p["sx"], p["sy"], samples, role=p.get("role", "fit"))
            )
        cal._rehydrate()
        # Модель: только для version ≥ 3 данные полноценные; старые — IDW.
        if cal.format_version >= 3 and d.get("model") == "gazepose" and cal._feats is not None:
            try:
                cal._pose_model = GazePoseModel().fit(cal._feats, cal._targets)
                cal.model_name = "gazepose"
            except (np.linalg.LinAlgError, ValueError):
                cal._pose_model = None
                cal.model_name = "idw4"
        else:
            cal.model_name = "idw4"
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
