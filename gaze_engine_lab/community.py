"""GazeMap and gazetrack, adapted for externally supplied frames and landmarks.

Copyright 2026 Fuad Mammadov (GazeMap, Apache-2.0).
Copyright (c) 2026 Washington X. Quevedo (gazetrack, MIT).
Notices and licenses: COMMUNITY.md.
"""

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .community_calibration import GazetrackCalibration
else:
    from community_calibration import GazetrackCalibration


_ETH_SHA256 = "9cad8d47ae99e769732c8eeda54f58a0d644c983b5269aa74b45f08d013ba63f"
_GAZEMAP_IDS = [33, 133, 362, 263, 61, 291]
_GAZETRACK_IDS = [1, 152, 33, 263, 61, 291]
_GAZETRACK_FACE = np.array(
    [
        [0, 0, 0],
        [0, -65, -13],
        [-45, 33, -28],
        [45, 33, -28],
        [-25, -28, -23],
        [25, -28, -23],
    ],
    dtype=np.float64,
)


def _asset(path, env, *, directory=False):
    value = path if path is not None else os.environ.get(env)
    if not value:
        raise RuntimeError(f"Модель недоступна: задайте {env}. Инструкция: COMMUNITY.md")
    resolved = Path(value).expanduser()
    if not (resolved.is_dir() if directory else resolved.is_file()):
        raise RuntimeError(f"Missing asset for {env}: {resolved}")
    return resolved


def _observations(frame, points, ids):
    if (
        frame is None
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or not frame.size
        or points is None
        or points.ndim != 2
        or points.shape[1] != 2
        or len(points) <= max(ids)
    ):
        return None
    image_points = points[ids].astype(np.float64)
    if (
        not np.isfinite(image_points).all()
        or np.linalg.matrix_rank(image_points - image_points.mean(axis=0)) < 2
    ):
        return None
    height, width = frame.shape[:2]
    intrinsics = np.array(
        [
            [width, 0.0, width / 2],
            [0.0, width, height / 2],
            [0.0, 0.0, 1.0],
        ]
    )
    return image_points, intrinsics


def _normalized_patch(frame, inv_intrinsics, rotation, center, size):
    distance = np.linalg.norm(center)
    if not np.isfinite(distance) or distance < 1e-8 or center[2] <= 0:
        return None
    forward = center / distance
    down = np.cross(forward, rotation[:, 0])
    norm = np.linalg.norm(down)
    if norm < 1e-8:
        return None
    down /= norm
    basis = np.stack((np.cross(down, forward), down, forward))
    width, height = size
    virtual = np.array(
        [
            [960.0, 0.0, width / 2],
            [0.0, 960.0, height / 2],
            [0.0, 0.0, 1.0],
        ]
    )
    warp = virtual @ np.diag((1.0, 1.0, 600.0 / distance)) @ basis @ inv_intrinsics
    return cv2.warpPerspective(frame, warp, size), basis


def _gaze_vector(pitch, yaw):
    return -np.array((np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)))


def _gaze_angles(vector):
    x, y, z = vector / np.linalg.norm(vector)
    return np.array((np.arcsin(np.clip(-y, -1.0, 1.0)), np.arctan2(-x, -z)))


def _gazemap_network(nn, torch):
    class GazeNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 20, kernel_size=5)
            self.conv2 = nn.Conv2d(20, 50, kernel_size=5)
            self.pool = nn.MaxPool2d(2)
            self.fc1 = nn.Linear(50 * 6 * 12, 500)
            self.fc2 = nn.Linear(502, 2)

        def forward(self, eye, head):
            eye = self.pool(self.conv1(eye).relu())
            eye = self.pool(self.conv2(eye).relu())
            eye = self.fc1(eye.flatten(1)).relu()
            return self.fc2(torch.cat((eye, head), dim=1))

    return GazeNet()


class GazeMapEngine:
    """GazeMap final CNN: combined camera-space [pitch, yaw] in radians."""

    def __init__(self, models_dir=None, face_model_path=None, *, fold=None):
        directory = _asset(models_dir, "GAZEMAP_MODELS_DIR", directory=True)
        face_path = _asset(face_model_path, "GAZEMAP_FACE_MODEL")
        fold = fold if fold is not None else os.environ.get("GAZEMAP_FOLD")
        paths = sorted(directory.glob("lopo_p[0-9][0-9].pt"))
        if fold is not None:
            paths = [path for path in paths if path.stem == f"lopo_{fold}"]
        if not paths:
            raise RuntimeError(f"No GazeMap final fold checkpoints in {directory} (fold={fold})")
        try:
            import torch
            from scipy.io import loadmat
        except ImportError as exc:
            raise RuntimeError("GazeMap requires PyTorch and SciPy") from exc

        model = np.asarray(loadmat(str(face_path))["model"], dtype=np.float64)
        if model.shape != (3, 6) or not np.isfinite(model).all():
            raise ValueError("Expected the original MPIIGaze 'model' matrix (3, 6)")
        self._face = np.ascontiguousarray(model.T)
        self._torch = torch
        self._models = []
        for path in paths:
            net = _gazemap_network(torch.nn, torch)
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self._models.append(net.eval())
        self._size = None
        self._reset_pose()

    def _reset_pose(self):
        self._rotation = self._translation = None
        self._rejects = 0

    def _pose(self, image_points, intrinsics):
        previous = self._rotation
        if previous is None:
            ok, rvec, tvec = cv2.solvePnP(
                self._face, image_points, intrinsics, None, flags=cv2.SOLVEPNP_EPNP
            )
            if not ok:
                return None
        else:
            rvec = cv2.Rodrigues(previous)[0]
            tvec = self._translation.reshape(3, 1).copy()
        ok, rvec, tvec = cv2.solvePnP(
            self._face,
            image_points,
            intrinsics,
            None,
            rvec,
            tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            return None
        rotation = cv2.Rodrigues(rvec)[0]
        translation = tvec.reshape(3)
        if previous is not None:
            cosine = np.clip((np.trace(previous.T @ rotation) - 1) / 2, -1.0, 1.0)
            if np.degrees(np.arccos(cosine)) > 15 and self._rejects < 10:
                rotation = previous
                self._rejects += 1
            else:
                self._rejects = 0
            u, _, vt = np.linalg.svd((previous + rotation) / 2)
            rotation = u @ vt
            translation = (self._translation + translation) / 2
        self._rotation, self._translation = rotation, translation
        return rotation, translation

    def _predict(self, eyes, heads):
        torch = self._torch
        eye_tensor = torch.from_numpy(np.stack(eyes)).float().div(255).unsqueeze(1)
        head_tensor = torch.from_numpy(np.asarray(heads, dtype=np.float32))
        with torch.inference_mode():
            return (
                torch.stack([net(eye_tensor, head_tensor) for net in self._models]).mean(0).numpy()
            )

    def infer(self, frame_bgr, points, geometry):
        if not self._models:
            return None
        observed = _observations(frame_bgr, points, _GAZEMAP_IDS)
        if observed is None:
            self._reset_pose()
            return None
        image_points, intrinsics = observed
        if self._size != frame_bgr.shape[:2]:
            self._reset_pose()
            self._size = frame_bgr.shape[:2]
        try:
            pose = self._pose(image_points, intrinsics)
        except cv2.error:
            self._reset_pose()
            return None
        if pose is None:
            self._reset_pose()
            return None
        rotation, translation = pose
        posed_face = self._face @ rotation.T + translation
        centers = posed_face[:4].reshape(2, 2, 3).mean(axis=1)
        inv_intrinsics = np.linalg.inv(intrinsics)
        eyes, heads, bases = [], [], []
        for index, center in enumerate(centers):
            normalized = _normalized_patch(frame_bgr, inv_intrinsics, rotation, center, (60, 36))
            if normalized is None:
                self._reset_pose()
                return None
            patch, basis = normalized
            gray = cv2.equalizeHist(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY))
            x, y, z = (basis @ rotation)[:, 2]
            mirror = -1 if index == 1 else 1
            eyes.append(gray[:, ::mirror])
            heads.append([np.arcsin(np.clip(y, -1, 1)), mirror * np.arctan2(x, z)])
            bases.append(basis)

        angles = self._predict(eyes, heads)
        if not np.isfinite(angles).all():
            return None
        combined = bases[0].T @ _gaze_vector(*angles[0]) + bases[1].T @ _gaze_vector(
            angles[1, 0], -angles[1, 1]
        )
        return _gaze_angles(combined) if np.linalg.norm(combined) > 1e-8 else None

    def close(self):
        self._models.clear()
        self._reset_pose()


class GazetrackEngine:
    """ETH-XGaze and gazetrack's native four angular features, in degrees."""

    def __init__(self, weights_path=None, *, device=None):
        path = _asset(weights_path, "GAZETRACK_WEIGHTS")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != _ETH_SHA256:
            raise RuntimeError("GAZETRACK_WEIGHTS does not match the pinned ETH-XGaze checkpoint")
        try:
            import torch
            from torchvision.models import resnet18
        except ImportError as exc:
            raise RuntimeError("gazetrack requires compatible PyTorch and torchvision") from exc
        self._torch = torch
        preferred = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device or os.environ.get("GAZETRACK_DEVICE", preferred))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model", checkpoint)
        model = resnet18(num_classes=2)
        model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
        self._model = model.eval().to(self._device)
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(self._device)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(self._device)

    def _predict(self, face_patch):
        rgb = cv2.cvtColor(face_patch, cv2.COLOR_BGR2RGB)
        x = self._torch.from_numpy(rgb).permute(2, 0, 1).to(self._device).float().div(255)
        with self._torch.inference_mode():
            return self._model(((x - self._mean) / self._std)[None])[0].tolist()

    def infer(self, frame_bgr, points, geometry):
        if self._model is None:
            return None
        observed = _observations(frame_bgr, points, _GAZETRACK_IDS)
        if observed is None:
            return None
        image_points, intrinsics = observed
        try:
            ok, rvec, tvec = cv2.solvePnP(
                _GAZETRACK_FACE, image_points, intrinsics, None, flags=cv2.SOLVEPNP_SQPNP
            )
        except cv2.error:
            return None
        if not ok or tvec[2, 0] <= 0 or not np.isfinite(rvec).all():
            return None
        rotation = cv2.Rodrigues(rvec)[0]
        center = rotation @ _GAZETRACK_FACE[2:].mean(axis=0) + tvec.ravel()
        normalized = _normalized_patch(
            frame_bgr, np.linalg.inv(intrinsics), rotation, center, (224, 224)
        )
        if normalized is None:
            return None
        patch, basis = normalized
        pitch, yaw = self._predict(patch)
        if not np.isfinite([pitch, yaw]).all():
            return None
        gaze_pitch, gaze_yaw = _gaze_angles(basis.T @ _gaze_vector(pitch, yaw))
        aligned = rotation @ np.diag([1.0, -1.0, -1.0])
        xy = np.hypot(aligned[0, 0], aligned[1, 0])
        head_yaw = np.arctan2(aligned[2, 0], xy)
        if xy > 1e-6:
            head_pitch = np.arctan2(-aligned[2, 1], aligned[2, 2])
        else:
            head_pitch = np.arctan2(-aligned[1, 2], aligned[1, 1])
        return np.degrees([gaze_yaw, gaze_pitch, head_yaw, head_pitch])

    def close(self):
        self._model = self._mean = self._std = None


ENGINES = {"gazemap": GazeMapEngine, "gazetrack": GazetrackEngine}
NATIVE_CALIBRATORS = {"gazetrack": GazetrackCalibration}
