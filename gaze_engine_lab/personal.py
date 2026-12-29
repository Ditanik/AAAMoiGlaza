"""Personal, multi-view regression. Only calibration groups are passed to fit_personal."""
import numpy as np

from .calibration import EXTENDED, train, predict

_LIGHT = np.rint(255*(np.arange(256)/255)**.72).astype("uint8")

PERSONAL = "Мой взгляд"
ROUTE = "19 фиксаций • автопроверка"
# Repeat anchors far apart in time. Keep all occurrences together in a CV fold.
TRAIN = [EXTENDED[i] for i in (0,1,2,7,9,3,4,0,8,11,6,10,5,12,2,1,4,3,0)]
BLOCKS = {"MediaPipe":slice(0,10), "OpenVINO":slice(10,13), "GazeFollower 1":slice(13,271)}


class PersonalEngine:
    """CPU inference on the same frame; no refitting in the capture thread."""
    def __init__(self, with_gf=True):
        from .ov import Engine
        from .ocular import extract
        self.extract = extract
        self.ov = Engine()
        self.gf = None
        if with_gf:
            from .gf import Engine as Follower
            try:
                self.gf = Follower()
            except Exception:
                self.ov.close()
                raise

    def infer(self, frame, points, geometry):
        eyes = self.extract(frame,points)
        vec = self.ov.infer(frame,points,geometry)
        if eyes is None or vec is None:
            return None
        parts = [geometry,vec]
        if self.gf:
            features = self.gf.infer(frame,points,geometry)
            if features is None:
                return None
            parts.append(features)
        return np.concatenate([*parts,eyes])

    @staticmethod
    def prepare(frame):
        # A fixed transfer function avoids brightness feedback from camera motion.
        import cv2
        return cv2.LUT(frame,_LIGHT)

    def close(self):
        self.ov.close()
        if self.gf:
            self.gf.close()


def _views(x, with_gf):
    """One block per source. Avoid treating every neuron as a separate vote."""
    x = np.asarray(x,float)
    iris = (x[...,0:2]+x[...,2:4])/2
    head = x[...,4:10]
    direction = np.arctan2(x[...,10:12],np.abs(x[...,12:13]))
    views = {"iris":iris,"pose":head,"direction":direction}
    if with_gf:
        views["mgaze"] = x[...,13:15]
        views["embedding"] = x[...,15:271]
    views["eyes"] = x[...,271 if with_gf else 13:]
    return views


def _fit_view(centers,noise,y,strength):
    # Between-target variation competes with the actual within-fixation noise.
    # A shared floor keeps inactive neurons and near-static pose axes quiet.
    mean = centers.mean(axis=0)
    sd = centers.std(axis=0)
    floor = max(float(np.sqrt(np.mean(sd**2)))*.25,1e-6)
    scale = np.sqrt(sd**2 + 3*noise.mean(axis=0) + floor**2)*np.sqrt(len(mean))
    z = (centers-mean)/scale
    offset = y.mean(0)
    coef = z.T @ np.linalg.solve(z@z.T + strength*np.eye(len(y)),y-offset)
    return mean,coef/scale[:,None],offset


def _apply(params,x):
    mean,coef,offset = params
    return (x-mean)@coef+offset


def _fit_experts(groups,y,with_gf):
    data = [_views(g,with_gf) for g in groups]
    experts = {}
    # Penalize eyes-only or head-only correlations by testing on entire unseen locations.
    folds = [np.all(y==xy,axis=1) for xy in np.unique(y,axis=0)]
    for name in data[0]:
        values = [g[name] for g in data]
        center = np.stack([np.median(v,axis=0) for v in values])
        noise = np.stack([np.mean((v-m)**2,axis=0) for v,m in zip(values,center)])
        if not center.shape[1]:
            raise ValueError("Отсутствуют признаки глаз")
        # Pose contributes as a correction to iris and ADAS, never as a standalone
        # estimator: pointing the head is not the task.
        if name=="pose":
            continue
        strengths = (.06,.55) if name in ("eyes","embedding") else (.04,.35)
        for strength in strengths:
            error = np.empty_like(y)
            for test in folds:
                params = _fit_view(center[~test],noise[~test],y[~test],strength)
                for i in np.flatnonzero(test):
                    delta = _apply(params,values[i])-y[i]
                    error[i] = np.mean(delta**2,axis=0)
            params = _fit_view(center,noise,y,strength)
            experts[f"{name}:{strength}"] = (params,error)
    return experts


def _pose_design(x):
    # Physical prior on coordinate units. Small changes of head pose are not
    # normalized to unit variance like actual changes of ocular direction.
    return np.concatenate((x[...,0:2]*.5+x[...,2:4]*.5,x[...,4:10]),axis=-1)


def _pose_expert(groups,y):
    scale = np.array([.035,.014,.15,.15,.15,.08,.08,.07])
    data = [_pose_design(g) for g in groups]
    centers = np.stack([np.median(v,0) for v in data])
    scatter = np.stack([(v-m).T@(v-m)/len(v) for v,m in zip(data,centers)])
    def fit(mask):
        x,t = centers[mask],y[mask]
        z = x-x.mean(0)
        gram = z.T@z + np.diag(scale**2)*.2 + scatter[mask].sum(0)
        return x.mean(0),np.linalg.solve(gram,z.T@(t-t.mean(0))),t.mean(0)
    errors = np.empty_like(y)
    for xy in np.unique(y,axis=0):
        test = np.all(y==xy,axis=1)
        params = fit(~test)
        for i in np.flatnonzero(test):
            errors[i] = np.mean((_apply(params,data[i])-y[i])**2,0)
    return fit(np.ones(len(y),bool)),errors


def fit_personal(groups,targets,with_gf):
    from .ocular import FEATURE_COUNT
    expected = (271 if with_gf else 13)+FEATURE_COUNT
    y = np.asarray(targets,float)
    if (y.shape!=(len(groups),2) or not np.isfinite(y).all() or len(np.unique(y,axis=0))<9
            or any(np.ndim(g)!=2 or np.shape(g)[1]!=expected or len(g)<7 or not np.isfinite(g).all() for g in groups)):
        raise ValueError("Недостаточно пригодных фиксаций")
    if np.linalg.matrix_rank(np.stack([np.median(g,0) for g in groups])-
                             np.median(groups[0],0))<2:
        raise ValueError("Нет сигнала по двум осям. Проверьте освещение и повторите.")
    experts = _fit_experts(groups,y,with_gf)
    experts["iris_pose:0.2"] = _pose_expert(groups,y)
    mse = np.array([err.mean(0) for _,err in experts.values()])
    # Smooth inverse-risk weighting separately on both axes. Penalize duplicate
    # variants so a family with two strengths gets one vote.
    reliability = 1/(.0025+mse)**2
    reliability[-1] *= 2
    weights = reliability/reliability.sum(0)
    models = {}
    for i,(name,(params,_)) in enumerate(experts.items()):
        models[name] = dict(params=[v.tolist() for v in params],weight=weights[i].tolist(),
                            cv_rmse=np.sqrt(mse[i]).tolist())
    refs = {}
    for name,part in BLOCKS.items():
        if name=="GazeFollower 1" and not with_gf:
            continue
        try:
            refs[name] = train([g[:,part] for g in groups],targets)
        except ValueError:
            # A constant source cannot form an independent control.
            continue
    model = dict(personal=models,with_gf=with_gf,controls=refs)
    if len(y)==len(TRAIN) and np.array_equal(y,TRAIN):
        # Estimate systematic contraction from repeated perimeter fixations.
        # Apply only when both sides agree, and regularize toward unit gain.
        points = np.stack([np.median([estimate(model,x) for x in g],0) for g in groups])
        for axis in range(2):
            low,high = y[:,axis].min(),y[:,axis].max()
            lo = points[y[:,axis]==low,axis]
            hi = points[y[:,axis]==high,axis]
            left,right = np.median(lo)-low,high-np.median(hi)
            if (min(left,right)>.012 and max(left,right)<.13 and
                    np.ptp(lo)<.18 and np.ptp(hi)<.18):
                gain = min(1.14,1+.8*(left+right)/(high-low))
                for expert in models.values():
                    # Preserve the shared 0.5 training center and pose reference.
                    params = expert["params"]
                    coef = np.asarray(params[1])
                    coef[:,axis] *= gain
                    params[1] = coef.tolist()
    return model


def pose_distance(model,pose):
    ref = np.asarray(model["personal"]["iris_pose:0.2"]["params"][0][2:])
    scale = np.array([.14,.14,.14,.038,.038,max(.005,.075*ref[-1])])
    return np.sum(((pose-ref)/scale)**2)


def append_calibration(previous,new):
    # Keep the original as the permanent reference and the last five additions.
    if previous["with_gf"] != new["with_gf"]:
        raise ValueError("Разные настройки камеры")
    return dict(previous,sessions=[*previous.get("sessions",[])[-4:],new])


def estimate(model,x):
    result = _single(model,x)
    if model.get("sessions"):
        members = [model,*model["sessions"]]
        distances = np.array([pose_distance(m,np.asarray(x[4:10])) for m in members])
        weights = np.exp(-.5*(distances-distances.min()))
        result = np.average([result,*[_single(m,x) for m in members[1:]]],axis=0,weights=weights)
    if "alignment" in model:
        result = np.r_[1.,result-.5] @ model["alignment"]+result
    if "head" in model:
        head=model["head"]
        delta = np.asarray(x[4:6])-head["origin"]
        radius = np.asarray(head["radius"])
        result += np.clip(delta,-radius,radius) @ head["coef"]
    if "edge_map" in model:
        center,negative,positive = np.asarray(model["edge_map"])
        delta = result-center
        result = .5+delta*np.where(delta<0,negative,positive)
    return result


def _single(model,x):
    views = _views(x,model["with_gf"])
    views["iris_pose"] = _pose_design(np.asarray(x))
    result = np.zeros(2)
    for key,expert in model["personal"].items():
        view = views[key.split(":")[0]]
        result += _apply(expert["params"],view)*expert["weight"]
    if "seating" in model:
        seat = model["seating"]
        radius = np.asarray(seat["radius"])
        change = np.clip(np.asarray(x[4:10])-seat["origin"], -radius, radius)
        result += np.clip((change/seat["scale"]) @ seat["weights"], -.20, .20)
    return result


EDGE_POINTS = [(.5,.5),(.055,.075),(.945,.925),(.945,.075),(.055,.925)]
EDGE_CHECK = [(.04,.5),(.5,.94),(.96,.5),(.5,.06),(.42,.55),
              (.09,.19),(.87,.86),(.91,.18),(.13,.83)]


def refine_edges(model, groups):
    """Fresh five-point session map. Never stack corrections or fit check targets."""
    if len(groups)!=5 or any(len(g)<7 for g in groups):
        raise ValueError("Нужно пять устойчивых фиксаций")
    base = {k:v for k,v in model.items() if k not in ("edge_map","session_pose")}
    points = np.array([np.median([estimate(base,x) for x in g],0) for g in groups])
    center = points[0]
    if not np.isfinite(points).all() or np.max(abs(center-.5))>.32:
        raise ValueError("Слишком большой сдвиг центра. Проверьте камеру и профиль.")
    gains = []
    for sign in (-1,1):
        pair = []
        for axis in range(2):
            targets = (np.asarray(EDGE_POINTS)[:,axis]-.5)*sign
            reached = (points[targets>0,axis]-center[axis])*sign
            if min(reached)<.12 or np.ptp(reached)>.28:
                raise ValueError("Края распознаны ненадёжно. Предыдущий профиль сохранён.")
            # Shrink toward unit gain, with a larger penalty on discordant corners.
            span = np.mean(reached)
            correction = (np.max(targets)-span)*span/(span**2+.018+np.ptp(reached)**2)
            pair.append(float(np.clip(1+correction,.8,1.35)))
        gains.append(pair)
    pose = np.median(groups[0][:,4:10],0)
    return dict(base,edge_map=[center.tolist(),*gains],session_pose=pose.tolist())


ANCHORS = [(0.5,0.5),(.12,.16),(.88,.84),(.88,.16),(.12,.84)]
FRESH = [(.27,.19),(.72,.81),(.86,.34),(.14,.66),(.43,.58),
         (.62,.16),(.87,.69),(.38,.84),(.13,.31)]
FINAL = [(.16,.29),(.68,.75),(.75,.2),(.26,.86),(.54,.55),
         (.36,.18),(.84,.51),(.48,.78),(.21,.57)]


def align(model,groups):
    """Five fresh training fixations; fit a small residual affine correction from scratch."""
    base = {k:v for k,v in model.items() if k!="alignment"}
    if len(groups)!=len(ANCHORS) or any(len(g)<7 for g in groups):
        raise ValueError("Для привязки нужны пять полных фиксаций")
    points = np.array([np.median([estimate(base,x) for x in g],0) for g in groups])
    if not np.isfinite(points).all() or np.any(np.ptp(points,axis=0)<.24):
        raise ValueError("Недостаточно различаются направления взгляда. Повторите калибровку.")
    z = np.column_stack((np.ones(len(points)),points-.5))
    residual = np.asarray(ANCHORS)-points
    weights = np.linalg.solve(z.T@z+np.diag([.25,.42,.42]),z.T@residual)
    if np.max(np.abs(weights[0]))>.3 or np.max(np.abs(weights[1:]))>.55:
        raise ValueError("Слишком большой сдвиг. Нужна полная калибровка.")
    return dict(base,alignment=weights.tolist())


def controls(model,x):
    return {name:predict(mapper,x[BLOCKS[name]]) if x is not None else None
            for name,mapper in model["controls"].items()}
