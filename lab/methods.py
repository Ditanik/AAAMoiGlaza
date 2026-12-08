"""Бэкенды «способов» для лаборатории gaze-клавиатуры.

Все способы — ЧУЖИЕ ОТКРЫТЫЕ подходы (подробности и ссылки —
docs/gaze-keyboard-research.md в ветке analytics/gaze-keyboard-market):

  1. EyeGestures v4        — чужая библиотека eyeGestures (GPL-3.0), pip install eyeGestures.
                             Оценка взгляда + внутренняя калибровка движущейся целью.
  2. MediaPipe + регрессия — открытый hobby-подход: FaceMesh 478 точек (смещение
                             радужки в глазнице + поза головы) → экран ridge-регрессией,
                             калибровка по 9 точкам.
  3. GazeTracking-стиль    — дискретные направления (идея github.com/antoinelame/GazeTracking,
                             MIT; здесь реализовано на MediaPipe вместо dlib).
  4. Blink-сканирование    — классика AAC (row-column scanning): выбор морганием,
                             взгляд вообще не вычисляется (EAR по FaceMesh).
  5. WebGazer.js           — чужая браузерная библиотека; лаборатория открывает
                             webgazer_keyboard.html в браузере по умолчанию.

Общий интерфейс бэкенда: start() -> process_frame(bgr, ts_ms) -> dict|None -> stop().
Типы событий, которые читает gaze_keyboard_lab.py:
  {"type": "gaze",  "x", "y", "calibrating", "calib_x", "calib_y", "progress", "face"}
  {"type": "dir",   "state": "up|down|left|right|center|wait_neutral", "face"}
  {"type": "blink", "blink": bool, "ear": float, "face"}
  {"type": "external"}  — способ живёт вне этого окна (браузер)
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Обёртка MediaPipe Face Landmarker (та же модель, что в gaze/tracker.py репо)
# ---------------------------------------------------------------------------

def _find_model() -> Optional[Path]:
    here = Path(__file__).resolve().parent
    # в репо код лежит в aaaglaza/, модель — в aaaglaza/models/; lab/ — в корне
    for cand in (here.parent / "aaaglaza" / "models" / "face_landmarker.task",
                 here.parent / "models" / "face_landmarker.task",
                 here / "models" / "face_landmarker.task"):
        if cand.exists():
            return cand
    return None


class _FaceLandmarks:
    """FaceLandmarker (video-режим) -> (478 landmarks | None, (yaw, pitch) | None).

    Поза головы — из матрицы трансформации MediaPipe (как в gaze/tracker.py).
    """

    def __init__(self) -> None:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions

        model = _find_model()
        if model is None:
            raise RuntimeError(
                "models/face_landmarker.task не найден (рядом с lab/ или в lab/models/)"
            )
        self._cv = cv2
        self._mp = mp
        opts = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._lm = FaceLandmarker.create_from_options(opts)
        self._ts = -1

    def process(self, bgr, ts_ms: float):
        rgb = self._cv.cvtColor(bgr, self._cv.COLOR_BGR2RGB)
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int(ts_ms)
        if ts <= self._ts:
            ts = self._ts + 1
        self._ts = ts
        res = self._lm.detect_for_video(img, ts)
        if not res.face_landmarks:
            return None, None
        pose = None
        if res.facial_transformation_matrixes:
            m = np.asarray(res.facial_transformation_matrixes[0], dtype=float)
            sy = float(np.clip(-m[2, 0], -1.0, 1.0))
            pose = (float(np.arcsin(sy)), float(np.arctan2(m[2, 1], m[2, 2])))
        return res.face_landmarks[0], pose

    def close(self) -> None:
        self._lm.close()


# ---------------------------------------------------------------------------
# Признаки глаз (индексы — стандарт MediaPipe Face Mesh 478, как в gaze/features.py)
# ---------------------------------------------------------------------------

_LEFT_IRIS = (468, 469, 470, 471, 472)    # глаз слева на фото
_RIGHT_IRIS = (473, 474, 475, 476, 477)   # глаз справа на фото
L_OUT, L_IN, L_TOP, L_BOT = 33, 133, 159, 145
R_OUT, R_IN, R_TOP, R_BOT = 263, 362, 386, 374
L_EAR_V = ((159, 145), (158, 144))
R_EAR_V = ((386, 374), (385, 373))


def _eye_features(lms, w: int, h: int, pose) -> Optional[dict]:
    """h (0..1 по ширине глазной щели), v (0..1 по высоте), ear, yaw, pitch."""
    if lms is None or len(lms) < 478:
        return None

    def p(i):
        return (lms[i].x * w, lms[i].y * h)

    def span(a, b):
        return abs(a - b) + 1e-6

    def iris(ids):
        xs = [p(i)[0] for i in ids]
        ys = [p(i)[1] for i in ids]
        return sum(xs) / len(xs), sum(ys) / len(ys)

    li_x, li_y = iris(_LEFT_IRIS)
    ri_x, ri_y = iris(_RIGHT_IRIS)

    def h_ratio(ix, ox, inx):
        lo, hi = (ox, inx) if ox <= inx else (inx, ox)
        return (ix - lo) / span(hi, lo)

    def v_ratio(iy, ty, by):
        lo, hi = (ty, by) if ty <= by else (by, ty)
        return (iy - lo) / span(hi, lo)

    hl = h_ratio(li_x, p(L_OUT)[0], p(L_IN)[0])
    hr = h_ratio(ri_x, p(R_OUT)[0], p(R_IN)[0])
    vl = v_ratio(li_y, p(L_TOP)[1], p(L_BOT)[1])
    vr = v_ratio(ri_y, p(R_TOP)[1], p(R_BOT)[1])

    def ear(pairs, hx0, hx1):
        width = span(p(hx0)[0], p(hx1)[0])
        verts = sum(abs(p(a)[1] - p(b)[1]) for a, b in pairs)
        return verts / (len(pairs) * width)

    ear = (ear(L_EAR_V, L_IN, L_OUT) + ear(R_EAR_V, R_IN, R_OUT)) / 2.0
    yaw, pitch = pose if pose else (0.0, 0.0)
    return {
        "h": (hl + hr) / 2.0,
        "v": (vl + vr) / 2.0,
        "ear": float(ear),
        "yaw": float(yaw),
        "pitch": float(pitch),
    }


# ---------------------------------------------------------------------------
# Базовый класс способа
# ---------------------------------------------------------------------------

class GazeMethod:
    id = "base"
    title = "базовый"
    kind = "gaze"      # gaze | dir | blink | external
    note = ""

    def __init__(self, screen_w: int, screen_h: int) -> None:
        self.screen_w = max(1, int(screen_w))
        self.screen_h = max(1, int(screen_h))
        self.face = False

    def start(self) -> None:
        pass

    def process_frame(self, bgr, ts_ms: float) -> Optional[dict]:
        raise NotImplementedError

    def stop(self) -> None:
        pass

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        return True, ""


# ---------------------------------------------------------------------------
# 1. MediaPipe Iris + ridge-регрессия (открытый hobby-подход)
# ---------------------------------------------------------------------------

class MpRidgeMethod(GazeMethod):
    """Смещение радужки в глазнице + поза головы -> точка экрана.

    Признаки: [h, v, h^2, v^2, h*v, yaw, pitch, 1] -> (nx, ny) в 0..1 экрана.
    Калибровка: 9 точек 3x3 (контроллер показывает цель и скармливает
    нам extract()); решаем ridge (Tikhonov, lambda=1e-3) через lstsq.
    Сэмплы хранятся в lab_calibration.json, модель переобучается при загрузке.
    """

    id = "mp_ridge"
    title = "MediaPipe Iris + ridge-регрессия (9 точек)"
    kind = "gaze"
    note = ("Открытый hobby-подход (FaceMesh + полином): нужна своя калибровка "
            "по 9 точкам — запустится автоматически после выбора способа.")

    def __init__(self, screen_w: int, screen_h: int,
                 calib_path: Optional[Path] = None) -> None:
        super().__init__(screen_w, screen_h)
        self.calib_path = Path(calib_path) if calib_path else None
        self._fl: Optional[_FaceLandmarks] = None
        self.W = None  # (8, 2)
        self.samples: list[list[float]] = []
        # калибровка по запросу контроллера (атрибуты читаются из потока камеры)
        self.collect_target: Optional[tuple[float, float]] = None
        self.collect_frames = 0
        self.need_per_point = 25
        self.fit_requested = False

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        ok, note = _mp_available()
        return ok, note

    # -- обслуживание калибровки -------------------------------------------
    def load_calibration(self) -> bool:
        if self.calib_path and self.calib_path.exists():
            try:
                data = json.loads(self.calib_path.read_text(encoding="utf-8"))
                self.samples = [list(map(float, s)) for s in data.get("samples", [])]
            except Exception:
                self.samples = []
        if len(self.samples) >= 9:
            self._fit()
        return self.W is not None

    def reset_calibration(self) -> None:
        self.samples = []
        self.W = None
        if self.calib_path and self.calib_path.exists():
            try:
                self.calib_path.unlink()
            except OSError:
                pass

    def extract(self, bgr, ts_ms: float) -> Optional[dict]:
        """Признаки одного кадра (для калибровщика)."""
        if self._fl is None:
            return None
        h_frame, w_frame = bgr.shape[:2]
        lms, pose = self._fl.process(bgr, ts_ms)
        return _eye_features(lms, w_frame, h_frame, pose)

    def add_sample(self, feat: dict, nx: float, ny: float) -> None:
        self.samples.append([feat["h"], feat["v"], feat["ear"],
                             feat["yaw"], feat["pitch"], float(nx), float(ny)])

    def save_and_fit(self) -> bool:
        if len(self.samples) < 9:
            return False
        self._fit()
        if self.W is not None and self.calib_path:
            try:
                self.calib_path.write_text(
                    json.dumps({"samples": self.samples}, ensure_ascii=False),
                    encoding="utf-8")
            except OSError:
                pass
        return self.W is not None

    @staticmethod
    def _design(feat: dict) -> list[float]:
        h, v = feat["h"], feat["v"]
        return [h, v, h * h, v * v, h * v, feat["yaw"], feat["pitch"], 1.0]

    def _fit(self) -> None:
        X = np.array([self._design({"h": s[0], "v": s[1], "yaw": s[3], "pitch": s[4]})
                      for s in self.samples], dtype=float)
        Y = np.array([[s[5], s[6]] for s in self.samples], dtype=float)
        lam = 1e-3
        A = X.T @ X + lam * np.eye(X.shape[1])
        try:
            self.W = np.linalg.solve(A, X.T @ Y)
        except np.linalg.LinAlgError:
            self.W = None

    # -- рабочий режим -------------------------------------------------------
    def begin_collect(self, nx: float, ny: float) -> None:
        """Контроллер: собрать сэмплы для точки калибровки (nx, ny)."""
        self.collect_target = (float(nx), float(ny))
        self.collect_frames = 0

    def start(self) -> None:
        self._fl = _FaceLandmarks()
        if self.W is None:
            self.load_calibration()

    def process_frame(self, bgr, ts_ms: float) -> Optional[dict]:
        if self.fit_requested:
            self.fit_requested = False
            ok = self.save_and_fit()
            return {"type": "calib_done", "ok": ok}
        if self._fl is None:
            return None
        h_frame, w_frame = bgr.shape[:2]
        lms, pose = self._fl.process(bgr, ts_ms)
        feat = _eye_features(lms, w_frame, h_frame, pose)
        if self.collect_target is not None:
            got = self.collect_frames
            if feat is not None:
                self.add_sample(feat, *self.collect_target)
                self.collect_frames += 1
                got = self.collect_frames
                if got >= self.need_per_point:
                    self.collect_target = None
            return {"type": "collect", "got": got,
                    "need": self.need_per_point, "face": feat is not None}
        self.face = feat is not None
        if feat is None or self.W is None:
            return {"type": "gaze", "x": None, "y": None,
                    "calibrating": False, "calib_x": None, "calib_y": None,
                    "progress": 0.0, "face": self.face,
                    "ear": feat["ear"] if feat else None}
        nx, ny = self.W.T @ self._design(feat)
        nx = float(np.clip(nx, 0.0, 1.0))
        ny = float(np.clip(ny, 0.0, 1.0))
        return {"type": "gaze", "x": nx * self.screen_w, "y": ny * self.screen_h,
                "calibrating": False, "calib_x": None, "calib_y": None,
                "progress": 1.0, "face": True, "ear": feat["ear"]}

    def stop(self) -> None:
        if self._fl is not None:
            self._fl.close()
            self._fl = None


# ---------------------------------------------------------------------------
# 2. GazeTracking-стиль: дискретные направления (без экранной калибровки)
# ---------------------------------------------------------------------------

class DirectionMethod(GazeMethod):
    """Идея github.com/antoinelame/GazeTracking (MIT): положение радужки
    относительно глазницы -> дискретные left|center|right (здесь ещё up/down).
    Экранной калибровки нет: при старте ~2 с смотрите в центр — запоминаем
    нейтраль. Дальше клавиатурой управляет контроллер (движение подсветки).
    """

    id = "directions"
    title = "GazeTracking-стиль: направления (смотрите в центр при старте)"
    kind = "dir"
    note = ("Идея открытой GazeTracking (MIT), реализовано на MediaPipe. "
            "Экран не калибруется: 2 секунды смотрите в центр — фиксируется "
            "нейтраль, дальше направления двигают подсветку по клавишам.")

    def __init__(self, screen_w: int, screen_h: int, dir_thr: float = 0.16,
                 invert_x: bool = False) -> None:
        super().__init__(screen_w, screen_h)
        self.dir_thr = float(dir_thr)
        self.invert_x = bool(invert_x)
        self._fl: Optional[_FaceLandmarks] = None
        self.neutral = None
        self._buf: list[tuple[float, float]] = []
        self._last_state = "center"
        self._run: list[str] = []

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        ok, note = _mp_available()
        return ok, note

    def start(self) -> None:
        self._fl = _FaceLandmarks()
        self.neutral = None
        self._buf = []
        self._last_state = "center"
        self._run = []

    def set_neutral_now(self, h: float, v: float) -> None:
        self.neutral = (h, v)

    def process_frame(self, bgr, ts_ms: float) -> Optional[dict]:
        h_frame, w_frame = bgr.shape[:2]
        lms, pose = self._fl.process(bgr, ts_ms)
        feat = _eye_features(lms, w_frame, h_frame, pose)
        self.face = feat is not None
        if feat is None:
            return {"type": "dir", "state": "wait_neutral", "face": False}

        if self.neutral is None:
            self._buf.append((feat["h"], feat["v"]))
            if len(self._buf) >= 45:
                hs = sorted(x for x, _ in self._buf)
                vs = sorted(y for _, y in self._buf)
                # медиана устойчивее среднего к морганиям
                self.neutral = (hs[len(hs) // 2], vs[len(vs) // 2])
            return {"type": "dir", "state": "wait_neutral",
                    "face": True, "collected": len(self._buf)}

        h0, v0 = self.neutral
        adx = (h0 - feat["h"]) if self.invert_x else (feat["h"] - h0)
        ady = feat["v"] - v0
        thr = self.dir_thr
        if abs(adx) >= thr and abs(adx) >= abs(ady):
            state = "left" if adx < 0 else "right"
        elif abs(ady) >= thr:
            state = "up" if ady < 0 else "down"
        else:
            state = "center"
        # гистерезис: состояние меняется после 3 кадров подряд
        self._run = ([state] + self._run)[:3]
        if len(self._run) == 3 and len(set(self._run)) == 1:
            self._last_state = state
        return {"type": "dir", "state": self._last_state, "face": True,
                "adx": adx, "ady": ady}

    def stop(self) -> None:
        if self._fl is not None:
            self._fl.close()
            self._fl = None


# ---------------------------------------------------------------------------
# 3. Blink-сканирование (row-column scanning, классика AAC)
# ---------------------------------------------------------------------------

class BlinkMethod(GazeMethod):
    """Строчно-столбцовое сканирование с выбором морганием.

    Взгляд не вычисляется вообще: детектор морганий (EAR по FaceMesh,
    порог настраивается) выдаёт событие «моргнул», контроллер тактом
    подсвечивает строки/клавиши. Так работали/работают сканирующие
    клавиатуры в AAC (см. research в docs/gaze-keyboard-research.md).
    """

    id = "blink_scan"
    title = "Blink-сканирование: выбор морганием (без взгляда)"
    kind = "blink"
    note = ("Классика AAC (row-column scanning): строки подсвечиваются по кругу, "
            "моргание выбирает строку, затем клавишу. Взгляд не нужен — "
            "работает даже без калибровки, но медленно.")

    def __init__(self, screen_w: int, screen_h: int, ear_thr: float = 0.20) -> None:
        super().__init__(screen_w, screen_h)
        self.ear_thr = float(ear_thr)
        self._fl: Optional[_FaceLandmarks] = None
        self._closed_frames = 0
        self._open_frames = 0
        self._was_closed = False
        self._last_blink_ts = 0.0
        self.last_ear: Optional[float] = None

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        ok, note = _mp_available()
        return ok, note

    def start(self) -> None:
        self._fl = _FaceLandmarks()
        self._closed_frames = self._open_frames = 0
        self._was_closed = False
        self._last_blink_ts = 0.0

    def process_frame(self, bgr, ts_ms: float) -> Optional[dict]:
        h_frame, w_frame = bgr.shape[:2]
        lms, pose = self._fl.process(bgr, ts_ms)
        feat = _eye_features(lms, w_frame, h_frame, pose)
        self.face = feat is not None
        if feat is None:
            return {"type": "blink", "blink": False, "ear": None, "face": False}

        ear = feat["ear"]
        self.last_ear = ear
        now = time.time()
        blink_event = False
        if ear < self.ear_thr:
            self._closed_frames += 1
            self._open_frames = 0
            if self._closed_frames >= 2:
                self._was_closed = True
        elif self._was_closed:
            self._open_frames += 1
            if self._open_frames >= 2:
                # глаз снова открыт — моргание завершилось
                self._was_closed = False
                self._closed_frames = 0
                self._open_frames = 0
                if now - self._last_blink_ts > 0.4:
                    self._last_blink_ts = now
                    blink_event = True
        return {"type": "blink", "blink": blink_event, "ear": float(ear), "face": True}

    def stop(self) -> None:
        if self._fl is not None:
            self._fl.close()
            self._fl = None


# ---------------------------------------------------------------------------
# 4. EyeGestures v4 (чужая библиотека, GPL-3.0)
# ---------------------------------------------------------------------------

class EyeGesturesMethod(GazeMethod):
    """Чужая библиотека eyeGestures (pip install eyeGestures, GPL-3.0).

    API v4 (проверено в этом репо на eyeGestures==4.0.0, см. gaze/engine_eyegestures.py):
        g = EyeGestures_v4()
        point, is_calibrating, calib_point = g.step(rgb_frame, width, height)
    Калибровка движущейся целью идёт внутри библиотеки; точку калибровки
    рисует контроллер. Модель между запусками не сохраняется (v4).
    """

    id = "eyegestures"
    title = "EyeGestures v4 (библиотека eyeGestures, GPL-3.0)"
    kind = "gaze"
    note = ("Чужая библиотека: сама ищет лицо и калибруется движущейся целью "
            "(следуйте за оранжевой точкой). Модель между запусками не "
            "сохраняется — калибровка каждый запуск.")

    def __init__(self, screen_w: int, screen_h: int) -> None:
        super().__init__(screen_w, screen_h)
        self._g = None
        self._v4_cls = None
        self._restart = False
        self.calibrating = True
        self.progress = 0.0

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        if importlib.util.find_spec("eyeGestures") is None:
            return False, "нет пакета eyeGestures (pip install eyeGestures)"
        return True, ""

    def start(self) -> None:
        model = _find_model()
        if model is not None:
            os.environ.setdefault("EYEGESTURES_FACE_LANDMARKER_MODEL", str(model))
        import contextlib
        import io

        import cv2
        from eyeGestures import EyeGestures_v4

        self._cv = cv2
        self._ctx = contextlib
        self._io = io
        self._g = EyeGestures_v4()
        self._v4_cls = EyeGestures_v4

    def process_frame(self, bgr, ts_ms: float) -> Optional[dict]:
        if self._g is None:
            return None
        if self._restart:
            self._restart = False
            self._g = self._v4_cls()
            self.calibrating = True
            self.progress = 0.0
        rgb = self._cv.cvtColor(bgr, self._cv.COLOR_BGR2RGB)
        # движок печатает «Caugh error …» на каждом кадре без лица — глушим
        with self._ctx.redirect_stdout(self._io.StringIO()):
            try:
                res = self._g.step(rgb, self.screen_w, self.screen_h)
            except Exception:
                return {"type": "gaze", "x": None, "y": None,
                        "calibrating": self.calibrating, "calib_x": None,
                        "calib_y": None, "progress": self.progress, "face": False}
        if not res or res[0] is None:
            return {"type": "gaze", "x": None, "y": None,
                    "calibrating": self.calibrating, "calib_x": None,
                    "calib_y": None, "progress": self.progress, "face": False}
        point, calibrating, calib = res
        self.calibrating = bool(calibrating)
        eng = getattr(self._g, "engine", None)
        if eng is not None:
            try:
                self.progress = float(eng.calib_counter) / max(1.0, float(eng.calib_max))
            except Exception:
                pass
        return {"type": "gaze", "x": float(point[0]), "y": float(point[1]),
                "calibrating": self.calibrating,
                "calib_x": float(calib[0]), "calib_y": float(calib[1]),
                "progress": self.progress, "face": True}

    def restart_calibration(self) -> None:
        from eyeGestures import EyeGestures_v4
        self._g = EyeGestures_v4()
        self.calibrating = True
        self.progress = 0.0

    def stop(self) -> None:
        self._g = None


# ---------------------------------------------------------------------------
# 5. WebGazer.js — браузерный способ (страница открывается отдельно)
# ---------------------------------------------------------------------------

class WebGazerMethod(GazeMethod):
    id = "webgazer"
    title = "WebGazer.js (браузер, страница откроется сама)"
    kind = "external"
    note = ("Чужая JS-библиотека (webgazer.cs.brown.edu). Лаборатория откроет "
            "lab/webgazer_keyboard.html в браузере: там своя клавиатура, "
            "калибровка кликами по точкам и dwell. Нужен интернет для CDN.")

    @classmethod
    def availability(cls) -> tuple[bool, str]:
        html = Path(__file__).resolve().parent / "webgazer_keyboard.html"
        if not html.exists():
            return False, "нет файла lab/webgazer_keyboard.html"
        return True, str(html)

    def process_frame(self, bgr, ts_ms: float) -> Optional[dict]:
        return {"type": "external"}


# ---------------------------------------------------------------------------
# Реестр способов
# ---------------------------------------------------------------------------

def _mp_available() -> tuple[bool, str]:
    if importlib.util.find_spec("mediapipe") is None:
        return False, "нет пакета mediapipe"
    if _find_model() is None:
        return False, "нет модели models/face_landmarker.task"
    return True, ""


ALL_METHODS = [EyeGesturesMethod, MpRidgeMethod, DirectionMethod,
               BlinkMethod, WebGazerMethod]


def method_availability() -> list[dict]:
    rows = []
    for cls in ALL_METHODS:
        ok, note = cls.availability()
        rows.append({"cls": cls, "ok": ok, "note": note})
    return rows
