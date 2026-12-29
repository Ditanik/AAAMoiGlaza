"""Experimental MPIIFaceGaze transfer. Comparison only, never controls input."""
import json
import numpy as np

FILENAME = "mpiiface-base-v1.json"
LABEL = "Общая сеть + 5 фиксаций"
SHAPES = {"mean":(10,), "scale":(10,), "w":(10,16), "b":(16,), "head":(17,2)}


def validate(data):
    if not isinstance(data,dict) or data.get("source")!="MPIIFaceGaze-V1":
        raise ValueError("Неверный источник общей сети")
    for key, shape in SHAPES.items():
        value = np.asarray(data.get(key))
        if (value.shape!=shape or value.dtype.kind not in "fiu" or
                not np.isfinite(value).all() or np.max(abs(value))>1e5 or
                (key=="scale" and np.min(value)<1e-6)):
            raise ValueError("Неверные веса общей сети: "+key)


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    return data


def design(model,x):
    z = (np.asarray(x,float)[...,:10]-model["mean"])/model["scale"]
    hidden = np.tanh(z @ model["w"]+model["b"])
    return np.concatenate([hidden, np.ones((*hidden.shape[:-1],1))],axis=-1)


def predict(model,x):
    return .5 + design(model,x) @ model["head"]


def adapt(model,x,y):
    """Regularized fine tuning of the output layer only."""
    validate(model)
    y = np.asarray(y,float)
    if (len(x)<5 or y.shape!=(len(x),2) or not np.isfinite(y).all()
            or np.linalg.matrix_rank(y-y.mean(0))<2):
        raise ValueError("Нужны пять различных направлений")
    h = design(model,x)
    if not np.isfinite(h).all() or np.linalg.matrix_rank(h)<3:
        raise ValueError("Недостаточно сигнала для общей сети")
    # Five observations cannot reliably estimate all 34 coefficients. Fit
    # just the two biases, with a zero-offset prior worth five observations.
    head = np.array(model["head"],float)
    head[-1] += (y-.5-h@head).sum(0)/(len(y)+5)
    result = dict(model,head=head.tolist())
    validate(result)
    return result
