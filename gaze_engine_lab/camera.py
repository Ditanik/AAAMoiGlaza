"""One owner per camera, one pending frame, no recording."""

from collections import deque
from threading import Condition, Event, Thread
from time import monotonic
import sys

import cv2
import numpy as np
from gaze_desktop.vision import VisionPipeline, MODEL_PATH, _head_angles
from pathlib import Path
from hashlib import sha256

HOME = Path.home() / ".gaze-engine-lab"
FACE_HASH = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def face_model(download=False):
    dest = HOME / "face_landmarker.task"
    if dest.exists() and sha256(dest.read_bytes()).hexdigest() == FACE_HASH:
        return dest
    if MODEL_PATH.exists():
        data = MODEL_PATH.read_bytes()
    elif download:
        from urllib.request import urlopen

        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        with urlopen(url, timeout=40) as response:
            data = response.read(8_000_000)
    else:
        raise FileNotFoundError("Нет модели лица. Запустите Start.cmd")
    if sha256(data).hexdigest() != FACE_HASH:
        raise ValueError("Ошибка SHA256 face_landmarker.task")
    HOME.mkdir(exist_ok=True)
    dest.write_bytes(data)
    return dest


class Landmarks:
    """Keep the original detector result so adapters don't detect twice."""

    def __init__(self, detector):
        self.detector = detector
        self.points = None
        self.angles = None

    def detect_for_video(self, image, timestamp):
        result = self.detector.detect_for_video(image, timestamp)
        if result.face_landmarks:
            self.points = np.array([(p.x, p.y) for p in result.face_landmarks[0]])
            transforms = getattr(result,"facial_transformation_matrixes",())
            if len(transforms):
                try:
                    self.angles = _head_angles(transforms[0])
                except ValueError:
                    self.angles = None
        return result

    def close(self):
        self.detector.close()


class Analyzer(VisionPipeline):
    def __init__(self):
        super().__init__(face_model())
        self._landmarker = Landmarks(self._landmarker)

    def analyze(self, engine, frame, t):
        self._landmarker.points = None
        self._landmarker.angles = None
        obs = self.process(frame, t, preview=False)
        points = self._landmarker.points
        eyes = []
        if points is not None and np.isfinite(points).all() and len(points) >= 478:
            # Keep the landmarker output normalized for independent lid tracking.
            points = points * frame.shape[1::-1]
            for pair in ([33, 133], [362, 263]):
                a, b = points[pair]
                x, y = np.rint((a + b) / 2).astype(int)
                w = max(6, int(np.linalg.norm(a - b) * 0.85))
                eyes.append(frame[max(0, y - w // 2) : y + w // 2, max(0, x - w) : x + w])
        features = None
        if obs.features is not None:
            raw = engine.infer(frame, points, obs.features)
            if raw is not None:
                raw = np.asarray(raw, float).reshape(-1)
                if raw.size >= 2 and np.isfinite(raw).all():
                    features = raw
        return obs, eyes, features


class Capture(Thread):
    def __init__(self, index):
        super().__init__(daemon=True)
        self.index = index
        self.stop = Event()
        self.cv = Condition()
        self.pending = self.error = None
        self.count = 0
        self.owner_lock = None
        self.hd = False
        self.timestamps = deque(maxlen=4096)

    def count_between(self, start, end):
        with self.cv:
            return sum(start <= t <= end for t in self.timestamps)

    def run(self):
        cap = None
        try:
            cap = cv2.VideoCapture(
                self.index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            )
            if not cap.isOpened():
                raise RuntimeError(
                    "Камера недоступна. Проверьте номер, разрешения и другие приложения."
                )
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if self.hd:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            times = deque(maxlen=32)
            while not self.stop.is_set():
                ok, image = cap.read()
                now = monotonic()
                if not ok or image is None:
                    raise RuntimeError("Нет сигнала камеры. Подключите её и запустите снова.")
                times.append(now)
                fps = (len(times) - 1) / max(now - times[0], 1e-6)
                with self.cv:
                    self.count += 1
                    self.timestamps.append(now)
                    self.pending = now, self.count, fps, image
                    self.cv.notify()
        except Exception as e:
            self.error = str(e)
        finally:
            try:
                if cap is not None:
                    cap.release()
            finally:
                if self.owner_lock:
                    self.owner_lock.release()
                self.stop.set()
                with self.cv:
                    self.cv.notify_all()

    def take(self, timeout):
        with self.cv:
            if not self.cv.wait_for(
                lambda: self.pending is not None or self.stop.is_set(), timeout
            ):
                raise TimeoutError("Камера перестала передавать кадры")
            packet, self.pending = self.pending, None
            return packet
