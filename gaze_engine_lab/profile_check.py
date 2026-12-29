"""Structural validation for locally saved calibration profiles.

Only schema, finiteness and feature dimensions are checked. No files are read here.
"""

from itertools import combinations_with_replacement
import math
import numbers
import re
import xml.etree.ElementTree as ET

import numpy as np


_PERSONAL = "Мой взгляд"
_PERSONAL_PROTOCOL = "Персональная модель"
_GENERAL_PROTOCOL = "Общий Ridge"
_GF_PROTOCOL = "Штатный GazeFollower SVR"
_NATIVE_PROTOCOL = "Штатный AAAMoiGlaza"
_GAZETRACK_PROTOCOL = "Gazetrack · полином LOO"
_MOTION_ROUTE = "Движение · 6 проходов"

_ENGINE_DIMS = {
    "AAAMoiGlaza · MediaPipe": 10,
    "OpenVINO · ADAS 0002": 3,
    "GazeFollower 1": 258,
    "gazetrack": 4,
    "gazemap": 2,
}
_SELECTORS = ("personal", "svr", "gazetrack", "native")
_EYES = 58
_EXPERT_DIMS = {
    "iris": 2,
    "direction": 2,
    "eyes": _EYES,
    "iris_pose": 8,
    "mgaze": 2,
    "embedding": 256,
}
_EXPERT_NAMES = (
    "iris:0.04",
    "iris:0.35",
    "direction:0.04",
    "direction:0.35",
    "eyes:0.06",
    "eyes:0.55",
    "iris_pose:0.2",
)
_GF_EXPERT_NAMES = (
    "mgaze:0.04",
    "mgaze:0.35",
    "embedding:0.06",
    "embedding:0.55",
)
_CONTROL_DIMS = {"MediaPipe": 10, "OpenVINO": 3, "GazeFollower 1": 258}
_GAZETRACK_POWERS = tuple(
    term
    for width in (1, 2)
    for term in combinations_with_replacement(range(4), width)
)


def _scalar(value, label, *, minimum=None, maximum=None, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{label}: ожидалось число")
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError(f"{label}: ожидалось число") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label}: недопустимое число")
    if minimum is not None and number < minimum:
        raise ValueError(f"{label}: значение вне диапазона")
    if maximum is not None and number > maximum:
        raise ValueError(f"{label}: значение вне диапазона")
    if positive and number <= 0:
        raise ValueError(f"{label}: значение должно быть положительным")
    return number


def _text_scalar(text, label, *, positive=False):
    try:
        value = float((text or "").strip())
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label}: ожидалось число") from exc
    return _scalar(value, label, positive=positive)


def _array(value, label):
    if (
        value is None
        or isinstance(value, (str, bytes, bytearray, dict, bool, np.bool_))
    ):
        raise ValueError(f"{label}: ожидался числовой массив")
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: ожидался числовой массив") from exc
    numbers_list = []
    for item in raw.flat:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, numbers.Real):
            raise ValueError(f"{label}: ожидался числовой массив")
        try:
            number = float(item)
        except (OverflowError, ValueError, TypeError) as exc:
            raise ValueError(f"{label}: ожидался числовой массив") from exc
        if not math.isfinite(number):
            raise ValueError(f"{label}: недопустимое число")
        numbers_list.append(number)
    return np.array(numbers_list, dtype=float).reshape(raw.shape)


def _expect(array, shape, label):
    if array.shape != shape:
        raise ValueError(f"{label}: неверная размерность")
    return array


def _only(model, selector):
    present = [name for name in _SELECTORS if name in model]
    if present != [selector]:
        raise ValueError("Модель не соответствует выбранному протоколу")


def _validate_ridge(model, dim, label, *, motion=False):
    weights = _array(model.get("weights"), f"{label}.weights")
    center = _array(model.get("center"), f"{label}.center")
    offset = _array(model.get("offset"), f"{label}.offset")
    if weights.ndim != 2 or weights.shape[1] != 2 or weights.shape[0] < 1:
        raise ValueError(f"{label}.weights: неверная размерность")
    if dim is not None and weights.shape[0] != dim:
        raise ValueError(f"{label}: неверная размерность признаков")
    if center.shape != (weights.shape[0],):
        raise ValueError(f"{label}.center: неверная размерность")
    _expect(offset, (2,), f"{label}.offset")
    if "penalty" not in model:
        raise ValueError(f"{label}: отсутствует penalty")
    _scalar(model["penalty"], f"{label}.penalty", positive=True)

    has_lag = "lag_s" in model
    has_error = "cv_error" in model
    if motion and not (has_lag and has_error):
        raise ValueError(f"{label}: отсутствуют поля движения")
    if has_lag != has_error:
        raise ValueError(f"{label}: неполные поля движения")
    if has_lag:
        _scalar(model["lag_s"], f"{label}.lag_s", minimum=0.0)
        _scalar(model["cv_error"], f"{label}.cv_error", minimum=0.0)


def _validate_expert(value, name, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label}: ожидался объект")
    for field in ("params", "weight", "cv_rmse"):
        if field not in value:
            raise ValueError(f"{label}: отсутствует {field}")
    params = value["params"]
    if not isinstance(params, (list, tuple)) or len(params) != 3:
        raise ValueError(f"{label}.params: неверная структура")
    dim = _EXPERT_DIMS[name.split(":", 1)[0]]
    _expect(_array(params[0], f"{label}.mean"), (dim,), f"{label}.mean")
    _expect(_array(params[1], f"{label}.coef"), (dim, 2), f"{label}.coef")
    _expect(_array(params[2], f"{label}.offset"), (2,), f"{label}.offset")
    weight = _expect(_array(value["weight"], f"{label}.weight"), (2,), f"{label}.weight")
    if np.any(weight < 0) or np.any(weight > 1):
        raise ValueError(f"{label}.weight: значение вне диапазона")
    error = _expect(_array(value["cv_rmse"], f"{label}.cv_rmse"), (2,), f"{label}.cv_rmse")
    if np.any(error < 0):
        raise ValueError(f"{label}.cv_rmse: значение вне диапазона")


def _validate_personal(model, key, data):
    _only(model, "personal")
    if "sessions" in model:
        sessions = model["sessions"]
        if not isinstance(sessions,list) or not 1<=len(sessions)<=5:
            raise ValueError("Неверное число дополнительных калибровок")
        for item in sessions:
            if (not isinstance(item,dict) or item.get("with_gf")!=model.get("with_gf")
                    or set(item)!={"personal","controls","with_gf"}):
                raise ValueError("Несовместимая дополнительная калибровка")
            _validate_personal(item,key,{})
    with_gf = model.get("with_gf")
    if not isinstance(with_gf, bool):
        raise ValueError("model.with_gf: ожидался логический признак")
    if "with_gf" in key:
        if not isinstance(key["with_gf"], bool):
            raise ValueError("key.with_gf: ожидался логический признак")
        if key["with_gf"] != with_gf:
            raise ValueError("Профиль не соответствует признакам GazeFollower")
    if "with_gf" not in key and "version" in key and key.get("engine") == _PERSONAL:
        raise ValueError("key: отсутствует with_gf")

    experts = model.get("personal")
    if not isinstance(experts, dict):
        raise ValueError("model.personal: ожидался объект")
    expected = set(_EXPERT_NAMES + (_GF_EXPERT_NAMES if with_gf else ()))
    if set(experts) != expected:
        raise ValueError("model.personal: отсутствуют или лишние эксперты")
    for name in sorted(expected):
        _validate_expert(experts[name], name, f"model.personal[{name}]")

    controls = model.get("controls")
    if not isinstance(controls, dict):
        raise ValueError("model.controls: ожидался объект")
    allowed = {"MediaPipe", "OpenVINO"} | ({"GazeFollower 1"} if with_gf else set())
    for name, value in controls.items():
        if name not in allowed or not isinstance(value, dict):
            raise ValueError(f"model.controls[{name}]: неверный контроль")
        _only_ridge(value, f"model.controls[{name}]")
        _validate_ridge(value, _CONTROL_DIMS[name], f"model.controls[{name}]")

    from .seating import ROUTE
    # A full 63-point fit can legitimately lack a correction: the person
    # stayed comfortable or held-out locations did not benefit from it.
    if "seating" in model and key.get("route") != ROUTE:
        raise ValueError("Профиль не соответствует маршруту посадок")
    if "seating" in model:
        seat = model["seating"]
        if not isinstance(seat, dict):
            raise ValueError("Нет параметров посадки")
        for field in ("origin", "neutral", "left", "radius", "scale", "weights"):
            shape = (6, 2) if field == "weights" else (6,)
            a = _expect(_array(seat.get(field), field), shape, field)
            if ((field == "scale" and min(a) < .005) or
                    (field == "radius" and (min(a) < 0 or max(a) <= 0)) or
                    (field in ("origin", "neutral", "left") and a[5] <= 0)):
                raise ValueError("Неверные параметры посадки")
        if np.any((np.asarray(seat["radius"]) == 0) & np.any(np.asarray(seat["weights"]) != 0,axis=1)):
            raise ValueError("Поправка по неизмеренной оси")
    if "alignment" in model:
        _expect(
            _array(model["alignment"], "model.alignment"),
            (3, 2),
            "model.alignment",
        )
    if "edge_map" in model or "session_pose" in model:
        edge = _expect(_array(model.get("edge_map"),"edge_map"),(3,2),"edge_map")
        pose = _expect(_array(model.get("session_pose"),"session_pose"),(6,),"session_pose")
        if (pose[-1]<=0 or np.max(abs(edge[0]-.5))>.32 or
                np.min(edge[1:])<.8 or np.max(edge[1:])>1.35):
            raise ValueError("Недостоверная поправка краёв или посадки")
    if "head" in model:
        head = model["head"]
        if not isinstance(head, dict):
            raise ValueError("model.head: ожидался объект")
        for field in ("origin", "coef", "radius"):
            if field not in head:
                raise ValueError(f"model.head: отсутствует {field}")
        _expect(_array(head["origin"], "model.head.origin"), (2,), "model.head.origin")
        _expect(_array(head["coef"], "model.head.coef"), (2, 2), "model.head.coef")
        radius = _expect(_array(head["radius"], "model.head.radius"), (2,), "model.head.radius")
        if np.any(radius <= 0):
            raise ValueError("model.head.radius: значение вне диапазона")
        if data.get("head_fit") not in ("full", "realign"):
            raise ValueError("head_fit: отсутствует или неверный")
        if "alignment_s" not in data:
            raise ValueError("alignment_s: отсутствует")
    if "head_fit" in data:
        if data["head_fit"] not in ("full", "realign"):
            raise ValueError("head_fit: неверный")
        if "head" not in model or "alignment_s" not in data:
            raise ValueError("head_fit: нет данных поправки")
    if "alignment_s" in data:
        _scalar(data["alignment_s"], "alignment_s", minimum=0.0)
        if "head" not in model:
            raise ValueError("alignment_s: нет данных поправки")


def _only_ridge(model, label):
    for name in _SELECTORS:
        if name in model:
            raise ValueError(f"{label}: лишний тип модели {name}")


def _validate_native(model):
    raw = model["native"]
    if not isinstance(raw, dict):
        raise ValueError("model.native: ожидался объект")
    for field in (
        "algorithm",
        "center",
        "scale",
        "anchors",
        "targets",
        "coefficients",
        "bias",
        "repairs",
        "vertical_mix",
    ):
        if field not in raw:
            raise ValueError(f"model.native: отсутствует {field}")
    if raw["algorithm"] != "pose":
        raise ValueError("model.native.algorithm: неверный алгоритм")
    center = _expect(_array(raw["center"], "model.native.center"), (10,), "model.native.center")
    scale = _expect(_array(raw["scale"], "model.native.scale"), (10,), "model.native.scale")
    if np.any(scale < 1e-6):
        raise ValueError("model.native.scale: значение вне диапазона")
    anchors = _array(raw["anchors"], "model.native.anchors")
    if anchors.ndim != 2 or anchors.shape[1] != 10 or not 6 <= anchors.shape[0] <= 90:
        raise ValueError("model.native.anchors: неверная размерность")
    targets = _expect(
        _array(raw["targets"], "model.native.targets"),
        (anchors.shape[0], 2),
        "model.native.targets",
    )
    if np.any(targets < 0) or np.any(targets > 1):
        raise ValueError("model.native.targets: значение вне диапазона")
    _expect(_array(raw["coefficients"], "model.native.coefficients"), (11, 2), "model.native.coefficients")
    _expect(_array(raw["bias"], "model.native.bias"), (2,), "model.native.bias")
    for name, value in (
        ("center", center),
        ("scale", scale),
        ("anchors", anchors),
        ("coefficients", _array(raw["coefficients"], "model.native.coefficients")),
        ("bias", _array(raw["bias"], "model.native.bias")),
    ):
        if np.max(np.abs(value)) > 1e5:
            raise ValueError(f"model.native.{name}: значение вне диапазона")
    _scalar(raw["vertical_mix"], "model.native.vertical_mix", minimum=0.0, maximum=1.0)
    repairs = raw["repairs"]
    if not isinstance(repairs, (list, tuple)):
        raise ValueError("model.native.repairs: ожидался список")
    if repairs:
        local = _array(repairs, "model.native.repairs")
        if local.ndim != 2 or local.shape[0] > 6 or local.shape[1] != 5:
            raise ValueError("model.native.repairs: неверная размерность")
        if np.any(local[:, 4] <= 0):
            raise ValueError("model.native.repairs: значение вне диапазона")


def _validate_svr(model):
    payload = model["svr"]
    if not isinstance(payload, str) or not payload.startswith('<?xml version="1.0"?>'):
        raise ValueError("model.svr: неверный XML-профиль")
    if re.search(r"(?i)(?<![a-z])(?:[+-]?(?:nan|inf(?:inity)?))(?![a-z])", payload):
        raise ValueError("model.svr: недопустимое число")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise ValueError("model.svr: некорректный XML") from exc
    if root.tag != "opencv_storage":
        raise ValueError("model.svr: неверный корень XML")
    for name in ("svr_x", "svr_y"):
        node = root.find(name)
        if node is None:
            raise ValueError(f"model.svr: отсутствует {name}")
        if (node.findtext("format") or "").strip() != "3":
            raise ValueError(f"model.svr.{name}: неверный формат")
        if (node.findtext("svmType") or "").strip() != "EPS_SVR":
            raise ValueError(f"model.svr.{name}: неверный тип")
        if (node.findtext("var_count") or "").strip() != "258":
            raise ValueError(f"model.svr.{name}: неверная размерность")
        kernel = node.find("kernel")
        if kernel is None or (kernel.findtext("type") or "").strip() != "RBF":
            raise ValueError(f"model.svr.{name}: неверное ядро")
        _text_scalar(kernel.findtext("gamma"), f"model.svr.{name}.gamma", positive=True)
        try:
            total = int((node.findtext("sv_total") or "").strip())
        except ValueError as exc:
            raise ValueError(f"model.svr.{name}: неверное число опорных векторов") from exc
        if total < 1:
            raise ValueError(f"model.svr.{name}: неверное число опорных векторов")
        vectors = node.find("support_vectors")
        rows = [] if vectors is None else list(vectors)
        if len(rows) != total:
            raise ValueError(f"model.svr.{name}: неполные опорные векторы")
        for row in rows:
            try:
                values = [float(token) for token in (row.text or "").split()]
            except ValueError as exc:
                raise ValueError(f"model.svr.{name}: нечисловой опорный вектор") from exc
            if len(values) != 258 or not all(math.isfinite(x) for x in values):
                raise ValueError(f"model.svr.{name}: неверный опорный вектор")
        decisions = node.find("decision_functions")
        decision_rows = [] if decisions is None else list(decisions)
        if len(decision_rows) != 1:
            raise ValueError(f"model.svr.{name}: отсутствует решение")
        decision = decision_rows[0]
        try:
            count = int((decision.findtext("sv_count") or "").strip())
            alpha = [float(x) for x in (decision.findtext("alpha") or "").split()]
        except ValueError as exc:
            raise ValueError(f"model.svr.{name}: неверные коэффициенты") from exc
        _text_scalar(decision.findtext("rho"), f"model.svr.{name}.rho")
        if count != total or len(alpha) != total or not all(math.isfinite(x) for x in alpha):
            raise ValueError(f"model.svr.{name}: неверные коэффициенты")


def _validate_gazetrack(model, key):
    values = model["gazetrack"]
    if not isinstance(values, (list, tuple)) or len(values) != 5:
        raise ValueError("model.gazetrack: неверная структура")
    _expect(_array(values[0], "model.gazetrack.mean"), (4,), "model.gazetrack.mean")
    scale = _expect(_array(values[1], "model.gazetrack.scale"), (4,), "model.gazetrack.scale")
    if np.any(scale <= 0):
        raise ValueError("model.gazetrack.scale: значение вне диапазона")
    powers = values[2]
    if not isinstance(powers, (list, tuple)) or len(powers) != len(_GAZETRACK_POWERS):
        raise ValueError("model.gazetrack.powers: неверная размерность")
    terms = []
    for term in powers:
        if not isinstance(term, (list, tuple)) or not 1 <= len(term) <= 2:
            raise ValueError("model.gazetrack.powers: неверный терм")
        if any(isinstance(i, bool) or not isinstance(i, numbers.Integral) or not 0 <= int(i) <= 3 for i in term):
            raise ValueError("model.gazetrack.powers: неверный терм")
        items = tuple(int(i) for i in term)
        if len(items) == 2 and items[0] > items[1]:
            raise ValueError("model.gazetrack.powers: неверный терм")
        terms.append(items)
    if set(terms) != set(_GAZETRACK_POWERS) or len(set(terms)) != len(terms):
        raise ValueError("model.gazetrack.powers: неверный набор термов")
    _expect(
        _array(values[3], "model.gazetrack.coefficients"),
        (len(_GAZETRACK_POWERS), 2),
        "model.gazetrack.coefficients",
    )
    _expect(_array(values[4], "model.gazetrack.offset"), (2,), "model.gazetrack.offset")
    screen = _expect(_array(model.get("screen"), "model.screen"), (2,), "model.screen")
    if np.any(screen <= 0):
        raise ValueError("model.screen: значение вне диапазона")
    if "screen" in key:
        key_screen = _expect(_array(key["screen"], "key.screen"), (2,), "key.screen")
        if not np.array_equal(screen, key_screen):
            raise ValueError("model.screen: не совпадает с экраном профиля")


def validate(data, expected_key):
    """Validate a profile before assigning it; return None or raise ValueError."""
    if not isinstance(data, dict):
        raise ValueError("Профиль должен быть объектом")
    if not isinstance(expected_key, dict):
        raise ValueError("Ожидаемый ключ должен быть объектом")
    key = data.get("key")
    if not isinstance(key, dict):
        raise ValueError("В профиле отсутствует ключ")
    if key != expected_key:
        raise ValueError("Ключ профиля не совпадает с ожидаемым")
    if "screen" in key:
        screen = _expect(_array(key["screen"], "key.screen"), (2,), "key.screen")
        if np.any(screen <= 0):
            raise ValueError("key.screen: значение вне диапазона")
    if "calibration_s" not in data:
        raise ValueError("В профиле отсутствует calibration_s")
    _scalar(data["calibration_s"], "calibration_s", minimum=0.0)
    if "alignment_s" in data:
        _scalar(data["alignment_s"], "alignment_s", minimum=0.0)
    if "head_fit" in data and data["head_fit"] not in ("full", "realign"):
        raise ValueError("head_fit: неверный")

    model = data.get("model")
    if not isinstance(model, dict) or not model:
        raise ValueError("В профиле отсутствует модель")

    engine = key.get("engine")
    protocol = key.get("protocol")
    if engine == _PERSONAL or protocol == _PERSONAL_PROTOCOL:
        _validate_personal(model, key, data)
    elif protocol == _GF_PROTOCOL:
        _only(model, "svr")
        _validate_svr(model)
    elif protocol == _NATIVE_PROTOCOL:
        _only(model, "native")
        _validate_native(model)
    elif protocol == _GAZETRACK_PROTOCOL:
        _only(model, "gazetrack")
        _validate_gazetrack(model, key)
    else:
        _only_ridge(model, "model")
        dim = _ENGINE_DIMS.get(engine)
        _validate_ridge(
            model,
            dim,
            "model",
            motion=key.get("route") == _MOTION_ROUTE,
        )
