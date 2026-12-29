"""Lid opening is measured even on frames rejected by gaze estimation."""
import numpy as np


def aperture(points, shape):
    if points is None or len(points) < 388:
        return None
    result = []
    for indices in ((33,133,159,145,158,153), (362,263,386,374,385,380)):
        a,b,c,d,e,f = points[list(indices)] * (shape[1], shape[0])
        width = np.linalg.norm(a-b)
        if width < 10:
            return None
        result.append((np.linalg.norm(c-d)+np.linalg.norm(e-f))/(2*width))
    return tuple(result) if np.isfinite(result).all() else None


class Blink:
    def __init__(self, duration):
        self.duration = duration
        self.last = self.since = self.closed = self.confirmed = None

    def update(self, t, ratio, ready):
        if self.last is None or not 0 < t-self.last <= .24 or ratio is None:
            self.since = self.closed = self.confirmed = None
        self.last = t
        if ratio is None:
            return False
        if max(ratio) < .48:
            if self.closed is None and self.since is not None and t-self.since >= .4:
                self.closed = t
            self.since = None
            self.confirmed = t
            return False
        click = (self.duration and ready and self.closed is not None
                 and self.confirmed-self.closed >= self.duration and t-self.closed <= 1.4)
        self.closed = None
        if not ready or click:
            self.since = None
        elif self.since is None:
            self.since = t
        return bool(click)
