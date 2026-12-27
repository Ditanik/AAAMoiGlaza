"""Open Model Zoo ADAS gaze inference from a BGR frame and MediaPipe geometry."""

import math

import cv2
import numpy as np

from .ov_fetch import verified_model


_EYE_INPUTS = (
    ("left_eye_image", (33, 133)),
    ("right_eye_image", (362, 263)),
)


def _adas_pose(yaw, pitch, roll):
    """Convert MediaPipe Rz(roll) Ry(yaw) Rx(pitch) to the OMZ convention."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rotation = np.array(
        [
            [cr * cy, cr * sy * sp - sr * cp, cr * sy * cp + sr * sp],
            [sr * cy, sr * sy * sp + cr * cp, sr * sy * cp - cr * sp],
            [-sy, cy * sp, cy * cp],
        ]
    )
    # MediaPipe: image-right, up, toward camera. OMZ: toward camera, right, up.
    axes = [2, 0, 1]
    omz = rotation[np.ix_(axes, axes)]
    cos_pitch = math.hypot(omz[0, 0], omz[1, 0])
    adas_pitch = math.atan2(-omz[2, 0], cos_pitch)
    if cos_pitch < 1e-8:
        # At gimbal lock, choose the equivalent rotation with zero roll.
        return math.degrees(math.atan2(-omz[0, 1], omz[1, 1])), math.degrees(adas_pitch), 0.0
    adas_yaw = math.atan2(omz[1, 0], omz[0, 0])
    adas_roll = math.atan2(-omz[2, 1], omz[2, 2])
    return tuple(map(math.degrees, (adas_yaw, adas_pitch, adas_roll)))


def _eye_tensor(frame, corners, roll):
    height, width = frame.shape[:2]
    if np.any(corners < 0) or np.any(corners >= (width, height)):
        return None
    side = int(1.8 * np.linalg.norm(corners[1] - corners[0]))
    if side < 2:
        return None
    x, y = np.rint(corners.mean(axis=0)).astype(int) - side // 2
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + side, width), min(y + side, height)
    crop = frame[y0:y1, x0:x1]
    if (x0, y0, x1, y1) != (x, y, x + side, y + side):
        crop = cv2.copyMakeBorder(
            crop, y0 - y, y + side - y1, x0 - x, x + side - x1, cv2.BORDER_REPLICATE
        )
    rotate = cv2.getRotationMatrix2D((side // 2, side // 2), roll, 1.0)
    crop = cv2.warpAffine(crop, rotate, (side, side), borderMode=cv2.BORDER_REPLICATE)
    crop = cv2.resize(crop, (60, 60), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(crop.transpose(2, 0, 1)[None], dtype=np.float32)


def _unit_gaze(raw, roll):
    vector = np.asarray(raw, dtype=np.float64).reshape(3)
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-8:
        return None
    x, y, z = vector / length
    radians = math.radians(roll)
    cosine, sine = math.cos(radians), math.sin(radians)
    return np.array([x * cosine + y * sine, -x * sine + y * cosine, z], dtype=np.float32)


class Engine:
    """One synchronous ADAS/request instance, for use by a single worker."""

    def __init__(self, device="CPU"):
        try:
            import openvino
        except ImportError as exc:
            raise RuntimeError("Установите openvino в окружение лаборатории.") from exc

        model = verified_model()
        core = openvino.Core()
        self._core, self._device = core, device
        config = {"PERFORMANCE_HINT": "LATENCY"}
        if device == "CPU" or device.startswith("CPU."):
            config.update(INFERENCE_NUM_THREADS=2, NUM_STREAMS=1, INFERENCE_PRECISION_HINT="f32")
        compiled = core.compile_model(core.read_model(model), device, config)
        self._request = compiled.create_infer_request()

    def infer(self, frame_bgr, points, geometry):
        request = self._request
        if (
            request is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
            or frame_bgr.dtype != np.uint8
            or frame_bgr.size == 0
            or not isinstance(points, np.ndarray)
            or points.ndim != 2
            or points.shape[1] != 2
            or len(points) <= 362
            or points.dtype.kind not in "iuf"
        ):
            return None
        try:
            geometry = np.asarray(geometry, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if geometry.shape != (10,) or not np.isfinite(geometry).all():
            return None
        yaw, pitch, roll = _adas_pose(*geometry[4:7])
        inputs = {"head_pose_angles": np.array([[yaw, pitch, 0.0]], dtype=np.float32)}
        for name, indices in _EYE_INPUTS:
            corners = points[list(indices)].astype(np.float64)
            if not np.isfinite(corners).all():
                return None
            eye = _eye_tensor(frame_bgr, corners, roll)
            if eye is None:
                return None
            inputs[name] = eye
        return _unit_gaze(request.infer(inputs)["gaze_vector"], roll)

    def memory_mib(self):
        try:
            stats = self._core.get_property(self._device, "GPU_MEMORY_STATISTICS")
            return (
                sum(stats[k] for k in ("cl_mem", "usm_device", "usm_shared") if k in stats) / 2**20
            )
        except RuntimeError:
            return None

    def close(self):
        self._request = None
