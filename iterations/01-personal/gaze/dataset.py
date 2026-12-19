"""Датасет для персональной модели взгляда (сбор движущейся целью).

Формат файла (JSON):
{
  "version": 1,
  "created": "2026-12-01T12:00:00",
  "screen": [1536, 864],
  "camera": 0,
  "routes": [
    {
      "camera_pose": 1,           # номер расстановки камеры (меняется между маршрутами)
      "duration_s": 40.0,
      "samples": [
        {"t": 0.83,               # время от старта маршрута, с
         "px": 612.3, "py": 342.1,# позиция цели в окне, px
         "f": [h, v, nh, nv, yaw, pitch, tx, ty, tz],  # признаки (gaze/features.py)
         "ear": 0.31, "corr": 0.83}                    # гейты: открытость глаз, корреляция окна
      ]
    }
  ]
}

Сэмплы пишутся только в «коррелированных» окнах (движение глаз согласовано
с целью) — это ключ к чистой разметке (pursuit calibration, Pfeuffer et al.,
UIST 2013). Все стабильные кадры без гейта дополнительно пишутся в
дебаг-лог (corr=-1) — по нему порог настраивается на реальных данных.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np

DS_VERSION = 1


class GazeDataset:
    def __init__(self, screen: tuple[int, int], camera: int = 0) -> None:
        self.created = datetime.now().isoformat(timespec="seconds")
        self.screen = [int(screen[0]), int(screen[1])]
        self.camera = int(camera)
        self.routes: list[dict] = []
        self.debug: list[dict] = []   # все стабильные кадры (для настройки гейта)

    # ------------------------------------------------------------------
    def start_route(self, camera_pose: int) -> None:
        self.routes.append({
            "camera_pose": int(camera_pose),
            "duration_s": 0.0,
            "samples": [],
        })

    def add_sample(self, t: float, px: float, py: float,
                   feat: tuple[float, ...], ear: float, corr: float,
                   gated: bool = True) -> None:
        s = {
            "t": round(float(t), 4),
            "px": round(float(px), 1),
            "py": round(float(py), 1),
            "f": [round(float(x), 6) for x in feat],
            "ear": round(float(ear), 4),
            "corr": round(float(corr), 3),
        }
        if gated:
            self.routes[-1]["samples"].append(s)
        else:
            # не прошёл гейт корреляции — только в дебаг-лог (corr=-1)
            self.debug.append(s)

    def end_route(self, duration_s: float) -> None:
        self.routes[-1]["duration_s"] = round(float(duration_s), 2)

    # ------------------------------------------------------------------
    @property
    def n_samples(self) -> int:
        return sum(len(r["samples"]) for r in self.routes)

    @property
    def n_debug(self) -> int:
        return len(self.debug)

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """(X: (N,9), Y: (N,2)) — признаки и цели в px окна."""
        xs: list[list[float]] = []
        ys: list[list[float]] = []
        for r in self.routes:
            for s in r["samples"]:
                xs.append(s["f"])
                ys.append([s["px"], s["py"]])
        if not xs:
            return np.zeros((0, 9)), np.zeros((0, 2))
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": DS_VERSION,
            "created": self.created,
            "saved": datetime.now().isoformat(timespec="seconds"),
            "screen": self.screen,
            "camera": self.camera,
            "routes": self.routes,
        }
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return p

    def save_debug(self, path: str | Path) -> Path:
        """Все стабильные кадры без гейта (corr=-1, если не прошёл) — для
        оффлайн-настройки порога корреляции."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "version": DS_VERSION,
            "created": self.created,
            "saved": datetime.now().isoformat(timespec="seconds"),
            "screen": self.screen,
            "n_debug": len(self.debug),
            "samples": self.debug,
        }
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "GazeDataset":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        ds = cls(tuple(data.get("screen", (1920, 1080))), data.get("camera", 0))
        ds.created = data.get("created", ds.created)
        ds.routes = data.get("routes", [])
        return ds

    @classmethod
    def merge(cls, paths: list[str | Path]) -> "GazeDataset":
        """Слить несколько файлов сессий в один датасет."""
        out: GazeDataset | None = None
        for p in paths:
            ds = cls.load(p)
            if out is None:
                out = ds
                continue
            out.routes.extend(ds.routes)
        assert out is not None
        return out


# =============================================================================
# Гейт преследования
# =============================================================================
def _detrend(v: np.ndarray) -> np.ndarray:
    """Убрать линейный тренд: остатки после прямой МНК."""
    idx = np.arange(len(v), dtype=np.float64)
    slope, inter = np.polyfit(idx, v, 1)
    return v - (slope * idx + inter)


def _rank(v: np.ndarray) -> np.ndarray:
    """Ранги значений (корреляция Спирмена без scipy)."""
    order = np.argsort(v, kind="stable")
    ranks = np.empty(len(v), dtype=np.float64)
    ranks[order] = np.arange(len(v), dtype=np.float64)
    return ranks


# Пороги «скачка» в окне: цель движется плавно (~7 px/кадр при 30 Гц),
# преследование глазами тоже плавное (~0.01 h-единиц/кадр). Скачок — саккада
# или артефакт: такие окна бракуем (в исследованиях саккады чистят).
TGT_JUMP_PX = 30.0
EYE_JUMP = 0.05


def correlation_ok(eye_hist: list[tuple[float, float]],
                   tgt_hist: list[tuple[float, float]],
                   min_r: float = 0.7) -> float | None:
    """Гейт преследования: глаза движутся согласованно с целью.

    Три ступени (окно ~10 кадров):
      1) непрерывность: скачок цели > TGT_JUMP_PX px или глаз > EYE_JUMP —
         саккада/артефакт, окно бракуем;
      2) детренд по осям: остаётся кривизна траектории — монотонный дрейф
         глаз больше не «коррелирует» с чем угодно; ось цели без кривизны
         (прямой участок) пропускается;
      3) ранговая корреляция Спирмена остатков: |r| ≥ min_r по обеим осям
         (ранги устойчивы к выбросам, в отличие от Pearson).
    Знак r игнорируется: направление «признак → экран» своё у каждой оси
    (зеркало кадра). Возвращает минимальный |r| или None.
    """
    n = len(eye_hist)
    if n < 5 or len(tgt_hist) != n:
        return None
    tgt = np.asarray(tgt_hist, dtype=np.float64)
    eye = np.asarray(eye_hist, dtype=np.float64)
    if np.abs(np.diff(tgt, axis=0)).max() > TGT_JUMP_PX:
        return None  # цель «прыгнула» — артефакт окна
    if np.abs(np.diff(eye, axis=0)).max() > EYE_JUMP:
        return None  # саккада в окне — бракуем
    r_min: float | None = None
    for axis in (0, 1):
        e = _detrend(eye[:, axis])
        t = _detrend(tgt[:, axis])
        if t.std() < 1e-6:
            continue  # локально прямой участок цели — ось неинформативна
        if e.std() < 1e-9:
            return None  # кривизны в движении глаз нет — преследования нет
        r = abs(float(np.corrcoef(_rank(e), _rank(t))[0, 1]))
        if math.isnan(r):
            return None
        if r_min is None or r < r_min:
            r_min = r
    if r_min is None:
        return None
    return r_min if r_min >= min_r else None
