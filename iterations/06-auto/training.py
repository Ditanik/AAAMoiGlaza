import numpy as np
from motion import Model, cell

GROUPS = ("АБВГД", "ЕЁЖЗИ", "ЙКЛМН", "ОПРСТ", "УФХЦЧ", "ШЩЪЫЬ", "ЭЮЯ.,")
CENTERS = np.array([[(i%3+.5)/3, .13+(i//3+.5)*.29] for i in range(9)])
CHECK = CENTERS[[4, 7, 8, 5, 2, 1, 0, 3, 6]] + np.array([
    [.04,-.04], [-.065,.04], [.055,-.05], [-.05,.03], [.05,-.05],
    [-.06,.04], [-.05,-.04], [.05,.045], [-.06,.03]])
GRID = np.array([(x,y) for y in (.16,.53,.9) for x in (.08,.29,.5,.71,.92)])
ROUNDS = [GRID[[7,6,5,0,1,2,3,4,9,14,13,8,12,11,10]],
          GRID[[10,5,0,6,11,12,7,2,1,3,8,13,14,9,4]], CHECK]
def coverage(size, cycle):
    # Nine stops per cycle. All 25 anchors visited over three rounds.
    margin = np.minimum(.10, 36 / np.asarray(size, dtype=float))
    grid = np.array([(x,y) for y in np.linspace(margin[1],1-margin[1],5)
                     for x in np.linspace(margin[0],1-margin[0],5)])
    routes = [[12,10,0,2,4,14,24,22,20],
              [6,1,7,3,8,9,13,18,17],
              [12,11,5,15,16,21,23,19,24]]
    return grid[routes[cycle%3]]


def pair_frames(a):
    # Keep both ends of a slow movement. Each vector is a real frame,
    # not a component-wise median mixing different poses.
    scale = np.array([.02,.015,.04,.04,.07,.07,3,3,4,.08,.05,.02,.02])
    pairs = []
    for part in np.array_split(np.asarray(a), 2):
        distances = np.linalg.norm((part - np.median(part,axis=0))/scale,axis=1)
        pairs.append(part[np.argmin(distances)])
    return pairs


def prefer(candidate, previous):
    # Require non-regression on hits and median, with bounded tail error.
    h, med, p90 = candidate
    h0, med0, p900 = previous
    return (h >= h0 and med <= med0 and p90 <= p900*1.1 and
            (h > h0 or med < med0 or p90 < p900))


class Predictor:
    def __init__(self, x, y):
        x, y = np.asarray(x), np.asarray(y)
        self.offset = np.zeros(2)
        self.pose = Model(x[:, :10], y)
        # Hold out complete target locations in BOTH postures, not random frames.
        folds = [np.isin([np.argmin(np.linalg.norm(GRID-p,axis=1)) for p in y], ids)
                 for ids in ([0,7,14], [1,8,10], [2,9,11], [3,5,12], [4,6,13])]
        options = [list(range(n)) for n in (6,10)]
        if x.shape[1] == 13:
            options.extend([[0,1,2,3,4,5,10], list(range(13))])
        scores = []
        for cols in options:
            a = x[:,cols]
            errors = []
            for test in folds:
                m = Model(a[~test], y[~test])
                errors.extend(np.linalg.norm(m.predict(a[test])-y[test], axis=1))
            scores.append(np.median(errors)+.5*np.percentile(errors,90))
        self.cols = options[int(np.argmin(scores))]
        self.m = Model(x[:,self.cols], y)

    def predict(self, x):
        return self.m.predict(np.asarray(x)[..., self.cols]) + self.offset

    def supported(self, x):
        return self.pose.supported(x[:10])

    def recenter(self, x):
        shift = .5 - self.predict(x) + self.offset
        if self.supported(x) and np.max(np.abs(shift)) <= .20:
            self.offset = shift
            return True
        return False


def evaluate(model, samples, size):
    errors, hits = [], 0
    for target, x in zip(CHECK, samples, strict=True):
        p = model.predict(x)
        errors.append(np.linalg.norm((p-target)*size))
        hits += int(model.supported(x) and cell(p) == cell(target))
    return hits, *np.percentile(errors, [50, 90])
