import numpy as np
from motion import Model, cell

GROUPS = ("АБВГД", "ЕЁЖЗИ", "ЙКЛМН", "ОПРСТ", "УФХЦЧ", "ШЩЪЫЬ", "ЭЮЯ.,")
CENTERS = np.array([[(i%3+.5)/3, .13+(i//3+.5)*.29] for i in range(9)])
ORDER = [4, 3, 0, 1, 2, 5, 8, 7, 6]
CHECK = CENTERS[[4, 7, 8, 5, 2, 1, 0, 3, 6]] + np.array([
    [.04,-.04], [-.065,.04], [.055,-.05], [-.05,.03], [.05,-.05],
    [-.06,.04], [-.05,-.04], [.05,.045], [-.06,.03]])
ROUNDS = [CENTERS[ORDER], CENTERS[ORDER[::-1]], CENTERS[[6,3,0,1,4,7,8,5,2]], CHECK]


class Predictor:
    def __init__(self, x, y):
        # Three rounds with the same targets but different head positions.
        x, y = np.asarray(x), np.asarray(y)
        scores = []
        for n in (2, 6, 10):
            errors = []
            for block in range(3):
                test = np.arange(len(x))//9 == block
                m = Model(x[~test, :n], y[~test])
                errors.extend(np.linalg.norm(m.predict(x[test, :n])-y[test], axis=1))
            scores.append(np.median(errors) + .5*np.percentile(errors, 90))
        self.n = (2, 6, 10)[int(np.argmin(scores))]
        self.m = Model(x[:, :self.n], y)
        self.pose = Model(x, y)

    def predict(self, x):
        return self.m.predict(np.asarray(x)[..., :self.n])

    def supported(self, x):
        return self.pose.supported(x)


def evaluate(model, samples, size):
    errors, hits = [], 0
    for target, x in zip(CHECK, samples, strict=True):
        p = model.predict(x)
        errors.append(np.linalg.norm((p-target)*size))
        hits += int(model.supported(x) and cell(p) == cell(target))
    return hits, *np.percentile(errors, [50, 90])
