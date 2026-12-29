"""Research-only cross-subject benchmark. No local user data is read."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gaze_engine_lab import transfer
from gaze_engine_lab.neural import _train


def train(rows):
    x,y = rows[:,1:11],rows[:,11:13]
    mean,scale = x.mean(0),np.maximum(x.std(0),.001)
    w = np.random.default_rng(42).normal(0,.1,(10,16))
    b,head,bias = np.zeros(16),np.zeros((16,2)),np.zeros(2)
    _train((x-mean)/scale,y-.5,(w,b,head,bias))
    return dict(source="MPIIFaceGaze-V1",mean=mean.tolist(),scale=scale.tolist(),
                w=w.tolist(),b=b.tolist(),head=np.vstack([head,bias]).tolist())


def benchmark(rows, check=None):
    from gaze_engine_lab.calibration import ridge, predict
    results = []
    for subject in np.unique(rows[:,0]):
        mask = rows[:,0] == subject
        model = train(rows[~mask])
        held = rows[mask] if check is None else check[check[:,0]==subject]
        x,y = held[:,1:11],held[:,11:13]
        if len(x)<25:
            raise ValueError(f"Too few observations: {int(subject)}")
        # Five disjoint adaptation examples; the rest are never used in fitting.
        adapted = transfer.adapt(model,x[:5],y[:5])
        base = ridge(x[:5],y[:5],.15)
        guesses = [.5,transfer.predict(model,x[5:]),transfer.predict(adapted,x[5:]),
                   predict(base,x[5:])]
        errors = np.stack([np.linalg.norm(g-y[5:],axis=1) for g in guesses],axis=1)
        results.append(errors)
        print(int(subject),len(errors),np.round(np.median(errors,0),3))
    joined = np.vstack(results)
    print("Center, general, transfer-5, ridge-5. Normalized XY median/P95",
          np.round(np.percentile(joined,[50,95],axis=0),4))


if __name__=="__main__":
    rows = np.load(sys.argv[1],allow_pickle=False)
    if rows.ndim!=2 or rows.shape[1]!=13 or not np.isfinite(rows).all() or len(np.unique(rows[:,0]))<3:
        raise ValueError("Insufficient independent participants")
    check = np.load(sys.argv[3],allow_pickle=False) if len(sys.argv)>3 else None
    if check is not None and (check.ndim!=2 or check.shape[1]!=13 or not np.isfinite(check).all()
            or not np.array_equal(np.unique(check[:,0]),np.unique(rows[:,0]))):
        raise ValueError("Invalid holdout or missing participants")
    benchmark(rows,check)
    model = train(rows)
    transfer.validate(model)
    path = Path(sys.argv[2])
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(model,allow_nan=False),encoding="utf-8")
    temporary.replace(path)
