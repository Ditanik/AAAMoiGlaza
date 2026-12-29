"""Inference worker. The engine never receives the target, mouse or profile."""

from dataclasses import dataclass
import os
from queue import Queue, Full, Empty
from threading import Thread, Event, Lock
from time import monotonic
import psutil
import numpy as np
from .camera import Analyzer, Capture
from .personal import PERSONAL, PersonalEngine

BASE = "AAAMoiGlaza · MediaPipe"
OV = "OpenVINO · ADAS 0002"
GF = "GazeFollower 1"


class Geometry:
    def infer(self, frame, points, geometry):
        return geometry

    def close(self):
        pass


def build(name, device="CPU",with_gf=True):
    if name==PERSONAL:
        return PersonalEngine(with_gf)
    if name == BASE:
        return Geometry()
    if name == OV:
        from .ov import Engine

        return Engine(device=device)
    if name == GF:
        from .gf import Engine

        return Engine()
    from .community import ENGINES

    if name == "gazetrack":
        return ENGINES[name](device=device.lower())
    return ENGINES[name]()


@dataclass
class Sample:
    t: float
    seq: int
    fps: float
    frame: np.ndarray
    obs: object
    eyes: list
    features: object
    latency: float
    cpu: float
    ram: float
    gpu_mib: float | None = None
    angles: tuple | None = None
    aperture: tuple | None = None


class Worker(Thread):
    _camera_locks = {}

    def __init__(self, index, name, device, with_gf=True,hd=False):
        super().__init__(daemon=True)
        self.capture = Capture(index)
        self.capture.hd = hd
        self.with_gf = with_gf
        self.name, self.device = name, device
        self.done = Event()
        self.queue = Queue(4)
        self.error = None

    def request_stop(self):
        self.done.set()
        with self.capture.cv:
            self.capture.stop.set()
            self.capture.cv.notify_all()

    def run(self):
        analyzer = engine = None
        try:
            if os.environ.get("GAZE_FETCH_ON_CAMERA")=="1":
                from .camera import face_model
                from .ov_fetch import verified_model
                face_model(download=True)
                if self.name in (OV, PERSONAL) and not self.done.is_set():
                    verified_model(download=True)
                if self.done.is_set():
                    return
            engine = build(self.name, self.device,self.with_gf)
            if self.done.is_set():
                return
            analyzer = Analyzer()
            proc = psutil.Process()
            cpu = proc.cpu_percent()
            gpu = None
            last_cpu = monotonic()
            if self.done.is_set():
                return
            lock = self._camera_locks.setdefault(self.capture.index, Lock())
            if not lock.acquire(False):
                raise RuntimeError(
                    "Драйвер ещё не освободил эту камеру. Переподключите устройство."
                )
            self.capture.owner_lock = lock
            self.capture.start()
            first = True
            while not self.done.is_set():
                packet = self.capture.take(15 if first else 2.5)
                if self.done.is_set():
                    break
                if packet is None:
                    self.error = self.capture.error
                    break
                first = False
                t, seq, fps, frame = packet
                analysis_frame = engine.prepare(frame) if self.name==PERSONAL else frame
                obs, eyes, x = analyzer.analyze(engine, analysis_frame, t)
                now = monotonic()
                if now - last_cpu >= 0.5:
                    cpu, last_cpu = proc.cpu_percent(), now
                    if self.device.startswith("GPU"):
                        gpu = engine.memory_mib()
                    elif self.device == "CUDA":
                        import torch

                        gpu = torch.cuda.memory_allocated() / 2**20
                from .blink import aperture
                sample = Sample(
                    t,
                    seq,
                    fps,
                    frame,
                    obs,
                    eyes,
                    x,
                    (now - t) * 1000,
                    cpu,
                    proc.memory_info().rss / 2**20,
                    gpu,
                    analyzer._landmarker.angles,
                    aperture(analyzer._landmarker.points, analysis_frame.shape) if self.name == PERSONAL else None,
                )
                try:
                    self.queue.put_nowait(sample)
                except Full:
                    # Preserve fresh capture timestamps after a busy UI frame.
                    try:
                        self.queue.get_nowait()
                    except Empty:
                        pass
                    self.queue.put_nowait(sample)
        except Exception as e:
            if not self.done.is_set():
                self.error = f"{type(e).__name__}: {e}"
        finally:
            self.capture.stop.set()
            for obj in (analyzer, engine):
                if obj:
                    try:
                        obj.close()
                    except Exception as e:
                        self.error = str(e)
            if self.capture.ident is not None:
                self.capture.join(2)
                if self.capture.is_alive():
                    self.error = "Драйвер не отвечает. Переподключите камеру или выберите другую."


class Filter:
    def __init__(self):
        self.xy = None
        self.last = 0.0

    def update(self, t, xy):
        if xy is None or self.xy is None or t - self.last > 0.4:
            self.xy = xy
        else:
            self.xy = self.xy + (xy - self.xy) * (1 - np.exp(-(t - self.last) / 0.10))
        self.last = t
        return self.xy
