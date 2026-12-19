"""Захват лица и радужки с веб-камеры через MediaPipe Face Landmarker (ФТ-1).

Модель face_landmarker.task возвращает 478 точек лица, включая
10 точек радужки (468–472 — правый глаз человека, 473–477 — левый).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe import Image as MpImage

# Путь к модели по умолчанию (рядом с корнем проекта)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


class FaceTracker:
    """Обёртка над MediaPipe Face Landmarker.

    Использование:
        tracker = FaceTracker(running_mode="video")
        landmarks = tracker.process(frame_bgr, timestamp_ms)
        # landmarks: список NormalizedLandmark или None, если лицо не найдено
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        running_mode: str = "video",  # "video" | "image"
        num_faces: int = 1,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Модель не найдена: {model_path}\n"
                "Скачайте face_landmarker.task:\n"
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/1/face_landmarker.task"
            )

        mode = {
            "video": mp.tasks.vision.RunningMode.VIDEO,
            "image": mp.tasks.vision.RunningMode.IMAGE,
        }.get(running_mode)
        if mode is None:
            raise ValueError(f"Неизвестный режим: {running_mode} (ожидается 'video' или 'image')")

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=mode,
            num_faces=num_faces,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._running_mode = running_mode
        self._last_ts_ms = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> Optional[list]:
        """Возвращает landmarks лица (478 NormalizedLandmark) или None.

        frame_bgr — кадр OpenCV (BGR). Для VIDEO-режима timestamp_ms должен
        монотонно возрастать (в миллисекундах).
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = MpImage(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self._running_mode == "image":
            result = self._landmarker.detect(mp_image)
        else:
            if timestamp_ms is None:
                raise ValueError("Для video-режима нужен timestamp_ms")
            if timestamp_ms <= self._last_ts_ms:
                # Задержка на всякий случай: время должно строго возрастать
                timestamp_ms = self._last_ts_ms + 1
            self._last_ts_ms = timestamp_ms
            result = self._landmarker.detect_for_video(mp_image, int(timestamp_ms))

        if not result.face_landmarks:
            return None
        return result.face_landmarks[0]

    def release(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
