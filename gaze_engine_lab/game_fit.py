"""Balance pursuit examples spatially before updating the personal network."""
import numpy as np

from .calibration import predict


def prepare(samples,model):
    if not samples:
        raise ValueError("Нет примеров взгляда. Проверьте видимость глаз и дождитесь движения мяча.")
    cells = {}
    for features,target in samples:
        x = np.asarray(features,float)
        xy = np.asarray(target,float)
        if (x.ndim!=1 or not np.isfinite(x).all() or xy.shape!=(2,)
                or not np.isfinite(xy).all() or np.any((xy<0)|(xy>1))):
            continue
        point = predict(model,x)
        if point is None or not np.isfinite(point).all() or np.linalg.norm(point-xy)>.23:
            continue
        key = tuple(np.minimum((xy*6).astype(int),5))
        cells.setdefault(key,[]).append((x,xy))
    groups,targets = [],[]
    for pairs in cells.values():
        if len(pairs)<7:
            continue
        xs,points = map(np.stack,zip(*pairs))
        center = np.median(points,axis=0)
        # Keep examples near the median rather than averaging across a bounce.
        close = np.linalg.norm(points-center,axis=1)<=.095
        if close.sum()>=7:
            groups.append(xs[close])
            targets.append(np.median(points[close],axis=0))
    if len(groups)<9 or np.min(np.ptp(targets,axis=0))<.35:
        raise ValueError("Мало разных участков. Следите за мячом дольше, попробуйте ещё минуту.")
    return groups,targets
