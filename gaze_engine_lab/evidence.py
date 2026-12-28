"""Write paired measurements, never pass validation labels into the estimators."""
from uuid import uuid4
import numpy as np
from .metrics import summarize
from .personal import PERSONAL


def paired_reports(history,meta,stage):
    pair = uuid4().hex
    meta = dict(meta,paired_run=pair,timing="shared_pipeline")
    diagnostics = []
    gate = False
    variants = {**stage.comparison,PERSONAL:stage.rows}
    for name,rows in variants.items():
        counts = [sum(r["trial"]==i and np.shape(r["pred"])==(2,) and np.isfinite(r["pred"]).all()
                      for r in rows) for i in range(9)]
        mode = "Общий Ridge • совместный замер" if name in stage.profile["model"]["controls"] else meta["protocol"]
        details = dict(meta,engine=name,protocol=mode,valid_trials=sum(c>0 for c in counts))
        history.add(details,rows)
        stats = summarize(details,rows)
        if stats["median_px"] is None:
            diagnostics.append(f"{name}: нет данных")
            continue
        diagnostics.append(f"{name}: {stats['median_px']:.0f} / {stats['p95_px']:.0f} px"
                           f"   •   попадания {stats['hit_rate']:.0%}")
        if name=="Мой взгляд · фильтр":
            # A coarse pointer only. Do not select or refit the model on the test set.
            gate = (min(counts)>=5 and stats["loss_rate"]<=.10 and
                    stats["hit_rate"]>=.75 and stats["p95_px"]<=.10*details["screen"][0]
                    and stats["jitter_px"] is not None and stats["jitter_px"]<=.04*details["screen"][0])
    return gate,"\n".join(diagnostics)


def zoom_reports(history,meta,stage):
    results = []
    pair = uuid4().hex
    for key,label in (("first","Первое наведение"),("final","После увеличения ×5")):
        rows = []
        for i,trial in enumerate(stage.zoom_trials):
            point = trial[key]
            err = np.linalg.norm((np.asarray(point)-trial["target"])*meta["screen"]) if point is not None else None
            rows.append(dict(trial=i,target=trial["target"],pred=point,hit=err is not None and bool(err<=40),
                             t=trial["t"]))
        details = dict(meta,paired_run=pair,engine=label,unit="attempt",radius_px=40,
                       valid_trials=sum(r["pred"] is not None for r in rows),
                       captured=len(rows),duration_s=None)
        history.add(details,rows)
        stats = summarize(details,rows)
        med = "—" if stats["median_px"] is None else f"{stats['median_px']:.0f} px"
        results.append(f"{label}: медиана {med}, в радиусе 40 px — {stats['hits']}/{len(rows)}")
    return "\n".join(results)
