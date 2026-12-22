"""Пакет трекинга взгляда для проекта «АААМоиГлаза».

Модули:
- tracker      — обёртка над MediaPipe Face Landmarker (захват лица и радужки)
- features     — извлечение признаков глаз (отношения зрачка, EAR, моргание)
- smoothing    — фильтры сглаживания координат (EMA; Kalman/One Euro — спринт 3)
- classifier   — классификация направления взгляда и состояния моргания
"""

from .camera import open_camera, scan_cameras
from .tracker import FaceTracker
from .features import BLINK_EAR, EyeFeatures, extract_eye_features
from .smoothing import CursorStabilizer, EMASmoother, OneEuroSmoother
from .classifier import GazeState, DirectionClassifier

__all__ = [
    "open_camera",
    "scan_cameras",
    "FaceTracker",
    "EyeFeatures",
    "BLINK_EAR",
    "extract_eye_features",
    "EMASmoother",
    "OneEuroSmoother",
    "CursorStabilizer",
    "GazeState",
    "DirectionClassifier",
]
