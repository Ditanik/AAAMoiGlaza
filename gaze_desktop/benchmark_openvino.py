"""Reproduce the CPU precision comparison on locally supplied Open Model Zoo weights."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .vision import VisionPipeline, _head_angles


MODEL_NAME = "gaze-estimation-adas-0002"


def eye_crop(frame, a, b):
    center = (a + b) / 2
    half_size = np.linalg.norm(a - b) * .8
    start = center - half_size
    end = center + half_size
    corners = np.float32((start, (end[0], start[1]), (start[0], end[1])))
    dst = np.float32(((0, 0), (59, 0), (0, 59)))
    crop = cv2.warpAffine(frame, cv2.getAffineTransform(corners, dst), (60, 60),
                          borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(crop.transpose((2, 0, 1))[None], dtype=np.float32)


def replay_inputs(path):
    capture = cv2.VideoCapture(str(path))
    pipeline = None
    inputs = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Видео не открывается: {path}")
        pipeline = VisionPipeline()
        fps = capture.get(cv2.CAP_PROP_FPS) or 30
        for i in range(100):
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = pipeline._mp.Image(image_format=pipeline._mp.ImageFormat.SRGB, data=rgb)
            result = pipeline._landmarker.detect_for_video(image, round(1000 * i / fps))
            if not result.face_landmarks or not len(result.facial_transformation_matrixes):
                continue
            landmarks = np.array([(p.x * width, p.y * height) for p in result.face_landmarks[0]])
            pose = np.rad2deg(_head_angles(result.facial_transformation_matrixes[0]))
            inputs.append({
                "right_eye_image": eye_crop(frame, *landmarks[[33, 133]]),
                "left_eye_image": eye_crop(frame, *landmarks[[362, 263]]),
                "head_pose_angles": np.array([pose], dtype=np.float32),
            })
    finally:
        capture.release()
        if pipeline:
            pipeline.close()
    if not inputs:
        raise ValueError("На тестовом видео не найдено лицо")
    return inputs


def measure(core, inputs, path):
    model = core.read_model(path)
    started = time.perf_counter()
    compiled = core.compile_model(model, "CPU", {
        "PERFORMANCE_HINT": "LATENCY",
        "INFERENCE_NUM_THREADS": 2,
        "NUM_STREAMS": 1,
        "INFERENCE_PRECISION_HINT": "f32",
    })
    compile_ms = (time.perf_counter() - started) * 1000
    request = compiled.create_infer_request()
    for sample in inputs[:20]:
        request.infer(sample)
    times, angles = [], []
    for sample in inputs * 4:
        started = time.perf_counter()
        outputs = request.infer(sample)
        times.append((time.perf_counter() - started) * 1000)
        angles.append(np.asarray(next(iter(outputs.values()))).reshape(3).copy())
    return {
        "weights_mib": (path.stat().st_size + path.with_suffix(".bin").stat().st_size) / 2**20,
        "compile_ms": compile_ms, "frames": len(times),
        "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
    }, np.asarray(angles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True,
                        help="каталог с подпапками FP32 и FP16-INT8")
    args = parser.parse_args()
    try:
        import openvino as ov
    except ImportError:
        parser.exit(2, "Для отдельного эксперимента требуется пакет openvino\n")
    inputs = replay_inputs(args.fixture)
    core = ov.Core()
    fp32_result, fp32 = measure(core, inputs, args.weights / "FP32" / (MODEL_NAME + ".xml"))
    int8_result, int8 = measure(core, inputs, args.weights / "FP16-INT8" / (MODEL_NAME + ".xml"))
    norm = np.linalg.norm(fp32, axis=1) * np.linalg.norm(int8, axis=1)
    valid = norm > 1e-8
    cosine = np.einsum("ni,ni->n", fp32[valid], int8[valid]) / norm[valid]
    disagreement = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    report = {
        "source": "fixture",
        "openvino": ov.get_version(),
        "cpu": core.get_property("CPU", "FULL_DEVICE_NAME"),
        "FP32": fp32_result,
        "FP16-INT8": int8_result,
        "median_disagreement_deg": float(np.median(disagreement)) if valid.any() else None,
        "p95_disagreement_deg": float(np.percentile(disagreement, 95)) if valid.any() else None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
