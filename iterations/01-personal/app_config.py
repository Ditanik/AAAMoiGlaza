"""Конфигурация приложения «АААМоиГлаза» (config.json рядом с app.py)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Config:
    camera: int = 0                 # индекс веб-камеры
    mirror: bool = True             # зеркало (смотреть влево = курсор влево)
    dwell_ms: int = 1000            # время удержания взгляда (ФТ-3: 600–2000)
    alpha: float = 0.35             # EMA-сглаживание
    face_width: int = 1280
    face_height: int = 720
    # Движок слежения:
    #   "self"        — наш MediaPipe + калибровка 20 точек (gaze/calibration.py)
    #   "eyegestures" — EyeGestures v4 (GPL-3.0): своя калибровка движущейся целью
    engine: str = "self"
    # Персональная модель (collector.py → personal_model.json): если обучена,
    # используется вместо калибровки 20 точек
    use_personal: bool = True
    # Дообучение прямо во время набора: dwell-активация клавиши = метка
    # («смотрел сюда»). Включается клавишей «Обучение» на клавиатуре.
    online_learning: bool = False
    # Инкубатор (incubator.py): GazeWorker отдаёт кропы глаз — для будущей
    # модели по картинке. Приложению не нужен, включается только инкубатором.
    crops: bool = False

    def clamp_dwell(self) -> None:
        self.dwell_ms = int(min(max(self.dwell_ms, 600), 2000))


def load_config(path: str | Path) -> Config:
    p = Path(path)
    cfg = Config()
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            for k, v in d.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    cfg.clamp_dwell()
    return cfg


def save_config(cfg: Config, path: str | Path) -> None:
    Path(path).write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
