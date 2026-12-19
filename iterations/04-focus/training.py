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
N = len(GRID)


class Predictor:
    def __init__(self, x, y):
        x, y = np.asarray(x), np.asarray(y)
        self.offset = np.zeros(2)
        self.pose = Model(x[:, :10], y)
        # Hold out complete target locations in BOTH postures, not random frames.
        folds = [np.isin([np.argmin(np.linalg.norm(GRID-p,axis=1)) for p in y], ids)
                 for ids in ([0,7,14], [1,8,10], [2,9,11], [3,5,12], [4,6,13])]
        options = [list(range(n)) for n in (2,6,10)]
        if x.shape[1] == 13:
            options.extend([[0,1,10], [0,1,2,3,4,5,10], list(range(13))])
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
