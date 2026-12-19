"""Пакет трекинга взгляда для проекта «АААМоиГлаза».

Модули:
- tracker      — обёртка над MediaPipe Face Landmarker (захват лица и радужки)
- features     — извлечение признаков глаз (отношения зрачка, EAR, моргание)
- smoothing    — фильтры сглаживания координат (EMA; Kalman/One Euro — спринт 3)
- classifier   — классификация направления взгляда и состояния моргания
"""

from .tracker import FaceTracker
from .features import EyeFeatures, extract_eye_features
from .smoothing import EMASmoother
from .classifier import GazeState, DirectionClassifier

__all__ = [
    "FaceTracker",
    "EyeFeatures",
    "extract_eye_features",
    "EMASmoother",
    "GazeState",
    "DirectionClassifier",
]
