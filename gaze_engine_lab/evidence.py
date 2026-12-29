"""Write paired measurements, never pass validation labels into the estimators."""
from uuid import uuid4
import numpy as np
from .metrics import summarize, frame_error_px
from .personal import PERSONAL


def _accurate(stats, width):
    return (stats["hit_rate"] is not None and stats["hit_rate"]>=.75 and
            stats["p95_px"] is not None and stats["p95_px"]<=.10*width and
            stats["max_jump_px"] is not None and stats["max_jump_px"]<=.20*width and
            stats["jitter_px"] is not None and stats["jitter_px"]<=.04*width)


def paired_reports(history,meta,stage):
    pair = uuid4().hex
    meta = dict(meta,paired_run=pair,timing="shared_pipeline",jump_threshold_px=100)
    diagnostics = []
    gate = False
    variants = {**stage.comparison,PERSONAL:stage.rows}
    medians = {}
    for name,rows in variants.items():
        counts = [sum(r["trial"]==i and np.shape(r["pred"])==(2,) and np.isfinite(r["pred"]).all()
                       for r in rows) for i in range(meta.get("expected_trials",9))]
        mode = "Общий Ridge • совместный замер" if name in stage.profile["model"]["controls"] else meta["protocol"]
        details = dict(meta,engine=name,protocol=mode,valid_trials=sum(c>0 for c in counts))
        history.add(details,rows)
        stats = summarize(details,rows)
        if stats["median_px"] is None:
            diagnostics.append(f"{name}: нет данных")
            continue
        medians[name] = stats["median_px"]
        diagnostics.append(f"{name}: {stats['median_px']:.0f} / {stats['p95_px']:.0f} px"
                           f"   •   {stats['hits']}/{stats['processed']} кадров ({stats['hit_rate']:.0%})")
        if name=="Мой взгляд · фильтр":
            # A single bad location must not disappear inside a good global score.
            trial_hits = [sum(bool(r["hit"]) for r in rows if r["trial"]==i)
                          for i in range(len(counts))]
            trial_sizes = [sum(r["trial"]==i for r in rows) for i in range(len(counts))]
            reliable = sum(n>=5 and h>=.75*total for h,n,total in zip(trial_hits,counts,trial_sizes))
            fine = sum(error is not None and error <= 40 for error in
                       (frame_error_px(r,meta["screen"]) for r in rows))
            diagnostics.append(f"  ≥75% попаданий и ≥5 прогнозов: {reliable}/{len(counts)} целей"
                               f" • потери {stats['loss_rate']:.0%}")
            diagnostics.append(f"  В радиусе 40 px: {fine}/{len(rows)} кадров ({fine/len(rows):.0%})")
            if stats["jump_pairs"]:
                diagnostics.append(f"  Скачок P95 / макс.: {stats['p95_jump_px']:.0f} / "
                                   f"{stats['max_jump_px']:.0f} px • >100 px: "
                                   f"{stats['jump_over_px']}/{stats['jump_pairs']}")
            # A coarse pointer only. Do not select or refit the model on the test set.
            gate = (min(counts)>=5 and min(trial_hits)>0 and stats["loss_rate"]<=.10 and
                    _accurate(stats,details["screen"][0]))
            if "seat" in rows[0]:
                gate = gate and meta.get("pose_verified",False) and all(
                    _accurate(summarize(details,[r for r in rows if bool(r["seat"])==moved]),
                              details["screen"][0]) for moved in (False,True))
    mixed = "Мой взгляд + 25% сети"
    previous = "До добавления посадки"
    if previous in medians and PERSONAL in medians:
        delta = medians[PERSONAL]-medians[previous]
        diagnostics.insert(0,f"Добавление посадки: изменение медианы {delta:+.0f} px (минус — лучше).")
    if mixed in medians and PERSONAL in medians:
        delta = medians[mixed]-medians[PERSONAL]
        diagnostics.append(f"Добавка личной сети: изменение медианы {delta:+.0f} px "
                           "(минус — лучше).")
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
