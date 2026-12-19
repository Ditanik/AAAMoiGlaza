"""Движок EyeGestures v4 (NativeSensors, GPL-3.0) — альтернативный трекер взгляда.

EyeGestures сам определяет лицо (свой MediaPipe FaceLandmarker внутри),
сам проводит калибровку движущейся целью и сам компенсирует позу головы;
нам остаётся подавать RGB-кадр и показывать цель калибровки на экране.

API v4 (проверено на eyeGestures==4.0.0, cp313 wheel):
    g = EyeGestures_v4(calibration_radius=1000)
    point, is_calibrating, calib_point = g.step(rgb_frame, width, height)
  - point        — точка взгляда в координатах экрана (width×height);
  - is_calibrating — True, пока идёт внутренняя калибровка;
  - calib_point  — позиция движущейся цели калибровки (её и рисуем).
Прогресс калибровки: g.engine.calib_counter / g.engine.calib_max
(engine появляется после первого step). Сохранения модели в v4 нет —
калибровка выполняется при каждом запуске.

Использование (GPL-3.0): при публичном распространении интерфейс должен
упоминать EyeGestures — в приложении строка состояния это делает.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_LANDMARKER = ROOT / "models" / "face_landmarker.task"


class EyeGesturesUnavailable(RuntimeError):
    """Пакет eyeGestures не установлен или несовместим."""


class EyeGesturesEngine:
    """Тонкая обёртка: BGR-кадр → точка экрана / цель калибровки."""

    def __init__(self, screen_w: int, screen_h: int) -> None:
        # Свой FaceLandmarker: не скачивать модель из сети, взять локальную
        if _LANDMARKER.exists():
            os.environ.setdefault(
                "EYEGESTURES_FACE_LANDMARKER_MODEL", str(_LANDMARKER)
            )
        try:
            from eyeGestures import EyeGestures_v4
        except Exception as e:  # noqa: BLE001
            raise EyeGesturesUnavailable(
                "Пакет eyeGestures не установлен.\n"
                "Установите: .venv-aaaglaza\\Scripts\\python.exe -m pip install eyeGestures"
            ) from e

        self._v4 = EyeGestures_v4
        self._W = max(1, int(screen_w))
        self._H = max(1, int(screen_h))
        self._g = EyeGestures_v4()
        self.calibrating = True
        self.done = 0
        self.total = 0
        self.version = "4"

    # ------------------------------------------------------------------
    def process(self, frame_bgr):
        """Обработать кадр.

        Возвращает (x, y, calibrating, calib_x, calib_y) либо None,
        если лицо не найдено (движок вернул None/ошибку).
        """
        import contextlib
        import io

        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # Движок на каждый кадр без лица печатает «Caugh error …» в stdout —
        # глушим: свои сообщения об ошибках у нас есть
        with contextlib.redirect_stdout(io.StringIO()):
            res = self._g.step(rgb, self._W, self._H)
        if not res or res[0] is None:
            return None
        point, calibrating, calib = res
        self.calibrating = bool(calibrating)
        eng = getattr(self._g, "engine", None)
        if eng is not None:
            try:
                self.done = int(eng.calib_counter)
                self.total = int(eng.calib_max)
            except Exception:  # noqa: BLE001
                pass
        return (
            float(point[0]),
            float(point[1]),
            self.calibrating,
            float(calib[0]),
            float(calib[1]),
        )

    # ------------------------------------------------------------------
    def restart(self) -> None:
        """Начать калибровку заново (пересоздание движка — единственный способ в v4)."""
        self._g = self._v4()
        self.calibrating = True
        self.done = 0
        self.total = 0

    # ------------------------------------------------------------------
    def set_screen(self, w: int, h: int) -> None:
        self._W = max(1, int(w))
        self._H = max(1, int(h))
