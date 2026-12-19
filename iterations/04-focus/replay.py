"""One local dataset, deduplicated by feature vector, whole routes held out."""
import json
import sys
import numpy as np
from motion import Model

def replay(path):
    with open(path, encoding="utf8") as file:
        data = json.load(file)
    seen, groups = set(), []
    for route in data["routes"]:
        rows = []
        for s in route["samples"]:
            f = tuple(s["f"])
            if f not in seen:
                seen.add(f)
                rows.append((*f, s["px"], s["py"]))
        if len(rows) >= 30:
            groups.append(np.array(rows))
    print("routes", [len(g) for g in groups])
    if len(groups) < 2:
        raise ValueError("Need at least two independent routes")
    for n in (2, 9):
        errors = []
        for i, g in enumerate(groups):
            train = np.vstack(groups[:i] + groups[i+1:])
            model = Model(train[:, :n], train[:, -2:]/data["screen"])
            p = model.predict(g[:, :n])*data["screen"]
            errors.extend(np.linalg.norm(p-g[:, -2:], axis=1))
        print(n, "features, median/p90 px", np.percentile(errors, [50,90]).round(1))

if __name__ == "__main__":
    replay(sys.argv[1])
