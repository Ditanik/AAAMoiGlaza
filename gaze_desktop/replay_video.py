"""Replay a local recording through the desktop vision pipeline."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from .vision import VisionPipeline


def replay_video(path: Path | str, limit: int | None = None, *, seconds: float | None = None,
                 on_frame=None) -> dict:
    if limit is not None and limit <= 0:
        raise ValueError("Число кадров должно быть положительным")
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("Продолжительность должна быть положительной")
    if not Path(path).is_file():
        raise ValueError("Укажи существующий локальный видеофайл")
    capture = cv2.VideoCapture(str(path))
    pipeline = None
    try:
        if not capture.isOpened():
            raise ValueError("Не удалось открыть видео")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("В видео отсутствует корректная частота кадров")
        pipeline = VisionPipeline()
        messages = Counter()
        samples = []
        accepted = longest_gap = gap = blink_frames = fallbacks = 0
        last_time = -1 / fps
        callback_seconds = 0.0
        # MediaPipe uses milliseconds. Keep replay anchored to the process clock
        # while advancing by media timestamps, independently of inference speed.
        started = time.monotonic()
        deadline = math.inf if seconds is None else started + seconds
        while (limit is None or len(samples) < limit) and time.monotonic() < deadline:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(timestamp) or timestamp < 0 or timestamp <= last_time:
                timestamp = last_time + 1 / fps
                fallbacks += 1
            last_time = timestamp
            result = pipeline.process(frame, started + timestamp, preview=False)
            if on_frame is not None:
                callback_started = time.monotonic()
                on_frame(len(samples), result)
                callback_seconds += time.monotonic() - callback_started
            samples.append(result.processing_ms)
            messages[result.message] += 1
            blink_frames += result.closed
            if result.features is None:
                gap += 1
                longest_gap = max(longest_gap, gap)
            else:
                accepted += 1
                gap = 0
        elapsed = time.monotonic() - started - callback_seconds
        if not samples:
            raise ValueError("Не удалось прочитать ни одного кадра")
        p50, p95 = np.percentile(samples, [50, 95])
        return {
            "source": "fixture",
            "frames": len(samples),
            "usable_frames": accepted,
            "usable_ratio": round(accepted / len(samples), 4),
            "longest_gap_frames": longest_gap,
            "both_eyes_closed_frames": blink_frames,
            "source_fps": fps,
            "timestamp_fallbacks": fallbacks,
            "processing_ms_p50": round(float(p50), 2),
            "processing_ms_p95": round(float(p95), 2),
            "decode_and_processing_fps": round(len(samples) / elapsed, 2),
            "messages": dict(sorted(messages.items())),
        }
    finally:
        try:
            if pipeline is not None:
                pipeline.close()
        finally:
            capture.release()


def main():
    parser = argparse.ArgumentParser(description="Локальная проверка трекинга по видео")
    parser.add_argument("video", type=Path)
    parser.add_argument("--limit", type=int, help="Ограничить число кадров")
    parser.add_argument("--seconds", type=float, help="Ограничить время обработки")
    args = parser.parse_args()
    try:
        report = replay_video(args.video, args.limit, seconds=args.seconds)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
