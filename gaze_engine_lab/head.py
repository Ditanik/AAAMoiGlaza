"""Fit residual sensitivity to turning the head while fixating one location."""
import numpy as np
from .personal import ANCHORS, align, estimate, pose_distance

HEAD = "Привязка и повороты головы"
FULL = "Новая калибровка с поворотами"
HEAD_TEST = "Проверка поворотов и наклонов"
TARGETS = ANCHORS + [ANCHORS[0]]*5
TEST_POINT = (.48,.46)
CUES = ["Голова прямо", "Чуть поверните голову влево", "Теперь вправо",
        "Чуть поднимите подбородок", "Чуть опустите подбородок", "Вернитесь в обычную позу"]


def pose_ok(i,pose,neutral,previous):
    delta = np.asarray(pose)-neutral
    if i==5:
        return bool(np.max(np.abs(delta))<.055)
    if i==0:
        return True
    axis = 0 if i<=2 else 1
    minimum = .065 if axis==0 else .046
    opposite = (i%2==1 or (previous[axis]-neutral[axis])*delta[axis]<0)
    return bool(opposite and minimum<=abs(delta[axis])<.27)


def session_geometry(model,current=None):
    if "session_pose" in model:
        return np.asarray(model["session_pose"])
    if current is not None and model.get("sessions"):
        model = min([model,*model["sessions"]],key=lambda m:pose_distance(m,current))
    return np.asarray(model["personal"]["iris_pose:0.2"]["params"][0][2:])


def direction_mismatch(model,geometry,center=None):
    """Relative steering has its own freshly observed neutral position."""
    if "personal" not in model:
        return ""
    if geometry is None or len(geometry)<10 or not np.isfinite(geometry[:10]).all():
        return "Не видно лица"
    current = np.asarray(geometry[4:10])
    reference = session_geometry(model,current)
    if (reference[5]<=0 or abs(current[5]/reference[5]-1)>.32
            or np.max(abs(current[3:5]-reference[3:5]))>.16
            or np.max(abs(current[:3]-reference[:3]))>.38):
        return "Камера или посадка сильно изменились. Проверьте экран и расстояние до камеры."
    if center is not None:
        if (center[5]<=0 or abs(current[5]/center[5]-1)>.18
                or np.max(abs(current[3:5]-center[3:5]))>.09
                or np.max(abs(current[:3]-center[:3]))>.25):
            return "Поза изменилась • пробел — заново задать центр"
    return ""


def mismatch(model,geometry):
    if "personal" not in model or geometry is None:
        return ""
    current = np.asarray(geometry[4:10])
    reference = session_geometry(model,current)
    if "seating" in model and "session_pose" not in model:
        seat = model["seating"]
        slack = np.array([.055,.055,.055,.012,.012,.035*reference[5]])
        if np.any(abs(current-seat["origin"]) > seat["radius"]+slack):
            return "Поза вне измеренного диапазона. Вернитесь ближе к обычной посадке."
    ratio = current[-1]/max(reference[-1],1e-6)
    if abs(ratio-1)>.15:
        return f"Масштаб лица изменился на {ratio-1:+.0%}. " + (
            "Подвиньтесь ближе." if ratio<1 else "Отодвиньтесь немного.")
    if np.max(abs(current[3:5]-reference[3:5]))>.07:
        return "Положение лица заметно изменилось. Вернитесь в исходную позу."
    if np.max(abs(current[:3]-reference[:3]))>.19:
        return "Верните голову в исходное положение."
    return ""


def compensated(model,groups,full=False):
    if len(groups)!=(6 if full else len(TARGETS)) or min(map(len,groups))<7:
        raise ValueError("Не все позы измерены")
    base = model if full else align({k:v for k,v in model.items() if k!="head"},groups[:5])
    samples = groups if full else [groups[0],*groups[5:]]
    poses = np.array([np.median(g[:,4:6],axis=0) for g in samples])
    for i in range(1,6):
        if not pose_ok(i,poses[i],poses[0],poses[i-1]):
            raise ValueError("Повороты не подтверждены. Повторите привязку.")
    if not full and any(mismatch(base,np.median(g,0)) for g in groups[:5]):
        raise ValueError("Исходный профиль устарел. Выберите новую калибровку с поворотами.")
    outputs = np.array([np.median([estimate(base,x) for x in g],0) for g in samples])
    origin = (poses[0]+poses[-1])/2
    z = poses-origin
    residual = (outputs[0]+outputs[-1])/2-outputs
    # Penalize cross-axis compensation. Trained on paired rotations, not on screen labels.
    coef = np.column_stack([np.linalg.solve(z.T@z+np.diag([.003,.012] if j==0 else [.012,.003]),
                                           z.T@residual[:,j]) for j in range(2)])
    if not np.isfinite(coef).all() or np.linalg.cond(z)>6:
        raise ValueError("Недостаточно независимых поворотов головы")
    # Only keep rotational sensitivities reproduced in both directions. A transient
    # shift in the neutral position should not be amplified during a turn.
    for axis,(left,right) in enumerate(((1,2),(3,4))):
        coef[axis] *= np.where(residual[left]*residual[right]<0,1.,0.)
    return dict(base,head=dict(origin=origin.tolist(),coef=coef.tolist(),
                               radius=np.max(np.abs(z),axis=0).tolist()))


def verify(rows):
    poses = []
    for i in range(5):
        observations = [r["pose"][:2] for r in rows if r["trial"]==i and r["pose"]]
        if len(observations)<5:
            return False
        poses.append(np.median(observations,axis=0))
    return all(pose_ok(i,poses[i],poses[0],poses[i-1]) for i in range(1,5))
