import time
import sys

from math import isfinite

from PyQt6.QtCore import QThread, pyqtSignal


class Camera(QThread):
    frame = pyqtSignal(float, object, str)
    failed = pyqtSignal(str)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config

    def run(self):
        import cv2
        from gaze import FaceTracker, extract_eye_features

        cfg = self.config
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture()
        try:
            if not cap.open(cfg.camera, backend):
                raise RuntimeError(f"Камера {cfg.camera} недоступна")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.face_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.face_height)
            with FaceTracker(running_mode="video") as tracker:
                warmup = 45
                while not self.isInterruptionRequested():
                    ok, image = cap.read()
                    if not ok:
                        raise RuntimeError("Камера перестала отдавать кадры")
                    if warmup and image.mean() <= 1.5:
                        warmup -= 1
                        if not warmup:
                            raise RuntimeError("Камера отдаёт чёрные кадры")
                        continue
                    warmup = 0
                    if cfg.mirror:
                        image = cv2.flip(image, 1)
                    now = time.monotonic()
                    landmarks = tracker.process(image, int(now * 1000))
                    feat = extract_eye_features(landmarks, image.shape) if landmarks else None
                    if feat is None:
                        self.frame.emit(now, None, "Лицо вне кадра")
                    elif feat.ear < 0.18:
                        self.frame.emit(now, None, "Глаза закрыты")
                    else:
                        values = (feat.h_ratio, feat.v_ratio, *feat.nose_norm)
                        if all(map(isfinite, values)):
                            self.frame.emit(now, values, "Лицо в кадре")
                        else:
                            self.frame.emit(now, None, "Некорректные признаки")
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            cap.release()
