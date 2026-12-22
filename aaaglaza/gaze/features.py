"""Извлечение признаков глаз из landmarks MediaPipe Face Mesh.

Считаем для каждого глаза:
- h_ratio — положение центра радужки между уголками глаза по горизонтали
  (0.0 = левее на изображении, 1.0 = правее, 0.5 = центр);
- v_ratio — положение радужки ПОПЕРЁК ЛИНИИ УГОЛКОВ глаза, в долях ширины
  глаза (0.5 = на линии уголков, >0.5 — ниже). В отличие от прежней формулы
  «между веками», не зависит от прищура/моргания и от наклона головы (roll):
  веки двигаются вместе с радужкой и искажают просвет, а линия уголков —
  стабильная опора;
- ear    — Eye Aspect Ratio (отношение высоты глаза к ширине) для детекта моргания.

Индексы landmarks — стандарт для MediaPipe Face Mesh (478 точек).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# --- Индексы landmarks (MediaPipe Face Mesh) ---------------------------------
NOSE_TIP = 1
# Глаз «справа на фото» (правый глаз человека, его правый — наш левый по краю)
RIGHT_EYE_OUTER = 362   # наружный уголок (ближе к краю изображения при фронтальном виде... уточнение ниже)
RIGHT_EYE_INNER = 263
# Глаз «слева на фото» (левый глаз человека)
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133

# Центры радужек (среднее по 5 точкам)
LEFT_IRIS_IDS = (468, 469, 470, 471, 472)
RIGHT_IRIS_IDS = (473, 474, 475, 476, 477)

# Веки для вертикального отношения
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374

# Пары точек для EAR (верх, низ) + горизонтальные точка/точка
LEFT_EAR_PAIRS = ((159, 145), (158, 144), (157, 153))
RIGHT_EAR_PAIRS = ((386, 374), (385, 373), (384, 380))
LEFT_EAR_H = (133, 33)
RIGHT_EAR_H = (362, 263)

# Контуры глаз для отрисовки
LEFT_EYE_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
RIGHT_EYE_CONTOUR = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)

# Порог EAR, ниже которого глаз считается закрытым. Такой кадр нельзя пускать
# в сглаживание и dwell: при моргании радужка теряется, а вертикаль «схлопывается».
BLINK_EAR = 0.16


@dataclass
class EyeFeatures:
    """Признаки взгляда для одного кадра."""

    h_ratio: float          # 0..1 по горизонтали (среднее по двум глазам)
    v_ratio: float          # 0.5 = линия уголков, >0.5 — ниже (среднее по глазам)
    ear: float              # Eye Aspect Ratio (среднее по глазам)
    left_iris_px: tuple[float, float]    # центр радужки левого глаза в пикселях
    right_iris_px: tuple[float, float]
    eye_centers_px: tuple[tuple[float, float], tuple[float, float]]  # центры глаз (для отрисовки)
    nose_norm: tuple[float, float] = (0.5, 0.5)  # кончик носа, норм. коорд. кадра (компенсация головы)
    face_found: bool = True


def _px(landmark, w: int, h: int) -> tuple[float, float]:
    """NormalizedLandmark → пиксельные координаты."""
    return (landmark.x * w, landmark.y * h)


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _ratio_along(
    value: float, a: float, b: float
) -> float:
    """Отношение точки value на отрезке a→b (обрезается в 0..1).

    Гарантирует, что порядок углов не важен: сначала меньшая координата.
    """
    lo, hi = (a, b) if a <= b else (b, a)
    span = hi - lo
    if span < 1e-6:
        return 0.5
    return float(np.clip((value - lo) / span, 0.0, 1.0))


def _eye_h_ratio(iris_x: float, outer_x: float, inner_x: float) -> float:
    """Горизонтальное отношение: 0 = к наружному/краевому концу, 1 = к внутреннему.

    Используем упорядоченные уголки, чтобы направление не зависело от того,
    какой уголок левый на изображении.
    """
    return _ratio_along(iris_x, outer_x, inner_x)


def _eye_v_offset(iris: tuple[float, float], outer: tuple[float, float],
                  inner: tuple[float, float]) -> float:
    """Вертикальное положение радужки ОТНОСИТЕЛЬНО ЛИНИИ УГОЛКОВ глаза.

    Считается перпендикулярно линии уголков (а не по оси Y картинки), поэтому
    наклон головы (roll) не примешивается; масштаб — ширина глаза, поэтому
    расстояние до камеры не влияет. 0.5 — радужка на линии уголков,
    больше 0.5 — ниже, меньше — выше.

    Почему не «между веками», как было раньше: веки двигаются вместе с
    радужкой и меняют просвет при моргании/прищуре, а горизонтальный поворот
    глаза меняет проекцию века. На синтетическом видео с известным сдвигом
    зрачка ±10 px старая формула давала перекрёстную связь с горизонталью
    +0.09 при собственном вертикальном ходе +0.13, новая — −0.001.
    """
    ex, ey = inner[0] - outer[0], inner[1] - outer[1]
    length = float(np.hypot(ex, ey))
    if length < 1e-6:
        return 0.5
    ux, uy = ex / length, ey / length
    # Нормаль к линии уголков, всегда направленная «вниз по картинке»:
    # у двух глаз линия уголков идёт в разные стороны, без этого знак
    # вертикали у глаз был бы противоположным.
    s = 1.0 if ux >= 0 else -1.0
    nx, ny = -uy * s, ux * s
    dx, dy = iris[0] - outer[0], iris[1] - outer[1]
    return float(np.clip(0.5 + (dx * nx + dy * ny) / length, 0.0, 1.0))


def _ear(landmarks: Sequence, pairs, horiz, w: int, h: int) -> float:
    """Eye Aspect Ratio: сумма вертикальных расстояний / (n * горизонтальное)."""
    verts = [_dist(_px(landmarks[a], w, h), _px(landmarks[b], w, h)) for a, b in pairs]
    width = _dist(_px(landmarks[horiz[0]], w, h), _px(landmarks[horiz[1]], w, h))
    if width < 1e-6:
        return 0.0
    return float(np.sum(verts) / (len(pairs) * width))


def extract_eye_features(landmarks: Sequence, frame_shape: tuple[int, ...]) -> Optional[EyeFeatures]:
    """Извлекает признаки глаз из landmarks одного лица.

    landmarks — список NormalizedLandmark (478 точек).
    frame_shape — shape кадра (h, w, ...).
    Возвращает None, если точек не хватает (например, модель без радужки).
    """
    if landmarks is None or len(landmarks) < 478:
        return None

    h, w = frame_shape[:2]

    # Центры радужек
    left_iris = np.mean([_px(landmarks[i], w, h) for i in LEFT_IRIS_IDS], axis=0)
    right_iris = np.mean([_px(landmarks[i], w, h) for i in RIGHT_IRIS_IDS], axis=0)

    # Уголки и веки
    left_outer = _px(landmarks[LEFT_EYE_OUTER], w, h)
    left_inner = _px(landmarks[LEFT_EYE_INNER], w, h)
    right_inner = _px(landmarks[RIGHT_EYE_INNER], w, h)
    right_outer = _px(landmarks[RIGHT_EYE_OUTER], w, h)
    left_top = _px(landmarks[LEFT_EYE_TOP], w, h)
    left_bottom = _px(landmarks[LEFT_EYE_BOTTOM], w, h)
    right_top = _px(landmarks[RIGHT_EYE_TOP], w, h)
    right_bottom = _px(landmarks[RIGHT_EYE_BOTTOM], w, h)

    # Горизонтальные отношения (среднее по глазам)
    # Обязательно с учётом зеркалирования кадра делается снаружи (в основном цикле)
    h_left = _eye_h_ratio(float(left_iris[0]), left_outer[0], left_inner[0])
    h_right = _eye_h_ratio(float(right_iris[0]), right_outer[0], right_inner[0])
    h_ratio = (h_left + h_right) / 2.0

    # Вертикальные отношения: поперёк линии уголков глаза (не по векам!)
    v_left = _eye_v_offset((float(left_iris[0]), float(left_iris[1])),
                           left_outer, left_inner)
    v_right = _eye_v_offset((float(right_iris[0]), float(right_iris[1])),
                            right_outer, right_inner)
    v_ratio = (v_left + v_right) / 2.0

    # EAR (моргание)
    ear = (_ear(landmarks, LEFT_EAR_PAIRS, LEFT_EAR_H, w, h)
           + _ear(landmarks, RIGHT_EAR_PAIRS, RIGHT_EAR_H, w, h)) / 2.0

    # Центры глаз (среднее уголков) — для отрисовки
    left_center = ((left_outer[0] + left_inner[0]) / 2, (left_top[1] + left_bottom[1]) / 2)
    right_center = ((right_outer[0] + right_inner[0]) / 2, (right_top[1] + right_bottom[1]) / 2)

    return EyeFeatures(
        h_ratio=float(h_ratio),
        v_ratio=float(v_ratio),
        ear=float(ear),
        left_iris_px=(float(left_iris[0]), float(left_iris[1])),
        right_iris_px=(float(right_iris[0]), float(right_iris[1])),
        eye_centers_px=(left_center, right_center),
        nose_norm=(float(landmarks[NOSE_TIP].x), float(landmarks[NOSE_TIP].y)),
        face_found=True,
    )
