"""Paired screen locations across seats. Only calibration groups enter the fit."""
import numpy as np

from .calibration import GRID, CHECK
from .personal import fit_personal, estimate

ROUTE = "63 фиксации • 7 положений"
CUES = ("Сядьте удобно", "Можно чуть сместиться влево", "Можно чуть сместиться вправо",
        "Можно чуть выпрямиться", "Можно сесть чуть ниже", "Можно сесть чуть ближе",
        "Можно сесть чуть дальше")
TARGETS = GRID * len(CUES)
# Same nine locations, first straight, then with translations. Every shifted
# location has a neutral measurement, without teaching on either pass.
CHECK_POSES = (0,) * len(CHECK) + (1, 1, 2, 2, 3, 3, 4, 5, 6)
CHECK_TARGETS = CHECK * 2


def _paired(values):
    """Subtract each screen location's mean across rounds."""
    rounds = values.reshape(len(CUES), len(GRID), -1)
    return (rounds - rounds.mean(0)).reshape(values.shape)


def _weights(z, residuals):
    return np.linalg.solve(z.T @ z + 2 * np.eye(z.shape[1]), -z.T @ residuals)


def fit_seats(groups, with_gf):
    if len(groups) != len(TARGETS):
        raise ValueError("Не все фиксации собраны")
    model = fit_personal(groups, TARGETS, with_gf)
    poses = np.stack([np.median(g[:, 4:10], 0) for g in groups])
    if np.any(poses[:, 5] <= 0):
        return model
    origin = poses.mean(0)
    scale = np.array([.12, .12, .12, .04, .04, max(.08 * origin[5], .005)])
    spans = np.ptp(poses.reshape(len(CUES), len(GRID), 6), axis=0)
    # Ignore axes with only incidental movement, or a shift seen at only a few targets.
    supported = np.median(spans, axis=0) >= .5 * scale
    if not supported.any():
        return model

    outputs = np.stack([np.median([estimate(model, x) for x in g], 0) for g in groups])
    z = (_paired(poses) / scale)[:, supported]
    residuals = _paired(outputs)
    locations = np.tile(np.arange(len(GRID)), len(CUES))
    improved = []
    for location in range(len(GRID)):
        test = locations == location
        correction = z[test] @ _weights(z[~test], residuals[~test])
        improved.append(np.mean((residuals[test] + correction)**2)
                        < .95 * np.mean(residuals[test]**2))
    if sum(improved) <= len(GRID) // 2:
        return model
    weights = np.zeros((6, 2))
    weights[supported] = _weights(z, residuals)
    model["seating"] = dict(origin=origin.tolist(), scale=scale.tolist(),
                            radius=np.max(abs(poses-origin), 0).tolist(),
                            weights=weights.tolist(), neutral=poses[0].tolist(),
                            left=poses[len(GRID)].tolist())
    return model


def verified(rows):
    centers = []
    for i in range(len(CHECK_POSES)):
        trial = [r for r in rows if r["trial"] == i]
        poses = [r["pose"] for r in trial if r.get("seat_ok") and r.get("pose") is not None]
        if len(poses) < max(5, .8 * len(trial)):
            return False
        poses = np.asarray(poses, dtype=float)
        if poses.shape != (len(poses), 6) or not np.isfinite(poses).all() or np.any(poses[:, 5] <= 0):
            return False
        centers.append(np.median(poses, axis=0))
    baseline, shifted = np.reshape(centers, (2, len(CHECK), 6))
    delta = shifted - baseline
    horizontal = delta[:4, 3]
    # Camera coordinates are unmirrored. Require opposite shifts without
    # assuming the sign of the first one or an exact starting position.
    sideways = (np.all(horizontal[:2] >= .018) and np.all(horizontal[2:] <= -.018)
                or np.all(horizontal[:2] <= -.018) and np.all(horizontal[2:] >= .018))
    scale_change = delta[:, 5] / baseline[:, 5]
    return bool(sideways and np.all(delta[4:6, 4] <= -.018) and delta[6, 4] >= .018
                and scale_change[7] >= .04 and scale_change[8] <= -.04)


def report(rows, screen):
    parts = []
    for moved, label in ((False, "Обычно"), (True, "После сдвига")):
        errors = [np.linalg.norm((np.asarray(r["pred"])-r["target"])*screen)
                  for r in rows if bool(r["seat"]) == moved and r["pred"] is not None]
        parts.append(f"{label}: {np.median(errors):.0f} px" if errors else label+": —")
    predictions = [[r["pred"] for r in rows if r["trial"]==i and r["pred"] is not None]
                   for i in range(len(CHECK_POSES))]
    if verified(rows) and all(predictions):
        centers = [np.median(group,0) for group in predictions]
        differences = np.diff(np.reshape(centers,(2,len(CHECK),2)),axis=0)[0]
        shift = np.median(np.linalg.norm(differences*screen,axis=1))
        parts.append(f"Сдвиг на тех же целях: {shift:.0f} px")
    else:
        parts.append("Сдвиги не подтверждены")
    return " • ".join(parts)
