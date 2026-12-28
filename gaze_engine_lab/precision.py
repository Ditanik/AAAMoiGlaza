"""Coarse-to-fine pointing. Crop selection has no access to the intended target."""
from collections import deque
import numpy as np


class Focus:
    def __init__(self):
        self.samples = deque(maxlen=50)

    def add(self,t,xy):
        if self.samples and t<=self.samples[-1][0]:
            return
        if xy is None or not np.isfinite(xy).all() or (self.samples and t-self.samples[-1][0]>.32):
            self.samples.clear()
        if xy is not None and np.isfinite(xy).all():
            self.samples.append((t,xy))

    def fixation(self,now):
        rows = [(t,p) for t,p in self.samples if 0<=now-t<=.75]
        if len(rows)<4 or now-rows[-1][0]>.25 or rows[-1][0]-rows[0][0]<.30:
            return None
        pts = np.array([p for _,p in rows])
        center = np.median(pts,0)
        if np.percentile(np.linalg.norm(pts-center,axis=1),75)>.13:
            return None
        return center


class Lens:
    factors = (1.,2.,5.)
    def __init__(self):
        self.origin = np.zeros(2)
        self.level = 0

    @property
    def factor(self):
        return self.factors[self.level]

    def original(self,xy):
        return self.origin + np.array(xy)/self.factor

    def onscreen(self,point):
        return (np.asarray(point)-self.origin)*self.factor

    def magnify(self,xy):
        center = self.original(xy)
        if self.level+1>=len(self.factors) or not np.isfinite(center).all():
            raise ValueError("Недоступный масштаб или неверные координаты")
        self.level+=1
        # Constrain only the image viewport, never the predicted gaze.
        self.origin = np.clip(center-.5/self.factor,0,1.-1/self.factor)


def inside(xy):
    return xy is not None and bool(np.all((np.asarray(xy)>=0)&(np.asarray(xy)<=1)))


ZOOM_TASK = "Уточнение ×5"
ZOOM_POINTS = [(.23,.27),(.77,.74),(.79,.18),(.21,.82),(.52,.37),(.45,.72)]
RELATIVE = "От центра к цели"
RELATIVE_POINTS = [(.24,.23),(.82,.83),(.78,.28),(.17,.72),(.67,.46),
                   (.41,.15),(.16,.54),(.55,.82),(.37,.64)]
