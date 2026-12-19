"""Local checkpoints only. Keep the last accepted dataset separate from the trial."""
from pathlib import Path
import numpy as np
from training import Predictor

ROOT = Path(__file__).resolve().parent / "profiles"


def path(name):
    return ROOT / (name + ".npz")


def save(name, x, y, model):
    ROOT.mkdir(parents=True, exist_ok=True)
    tmp = path(name).with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, x=x, y=y, offset=model.offset)
    tmp.replace(path(name))


def load(name):
    with np.load(path(name), allow_pickle=False) as data:
        x, y, offset = data["x"], data["y"], data["offset"]
    if (x.ndim != 2 or x.shape[1] != 13 or y.shape != (len(x),2)
            or len(x) < 30 or offset.shape != (2,) or
            not all(np.isfinite(a).all() for a in (x,y,offset))):
        raise ValueError("Invalid profile")
    model = Predictor(x,y)
    model.offset = offset
    return list(x), list(y), model
