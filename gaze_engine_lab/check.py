"""Offline replay or explicit live camera smoke test, without recording."""

import argparse
from time import monotonic
import cv2
import numpy as np
from .camera import Analyzer, Capture
from .runtime import BASE, GF, OV, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video")
    source.add_argument("--camera", type=int)
    parser.add_argument("--frames", type=int, default=60)
    args = parser.parse_args()
    names = [BASE, OV, GF]
    try:
        from .community import ENGINES

        names.extend(ENGINES)
    except ImportError:
        pass
    settings = {}
    for name in names:
        try:
            settings[name] = (build(name), [], [])
        except Exception as e:
            print(name, "UNAVAILABLE:", e)
    detector = Analyzer()
    if args.video:
        src = cv2.VideoCapture(args.video)
    else:
        src = Capture(args.camera)
        src.start()
    try:
        for i in range(args.frames):
            if args.video:
                ok, frame = src.read()
                if not ok:
                    break
                t = (i + 1) / max(1, src.get(cv2.CAP_PROP_FPS))
            else:
                packet = src.take(15 if not i else 3)
                if packet is None:
                    raise RuntimeError(src.error)
                t, seq, fps, frame = packet
            obs, eyes, x = detector.analyze(settings[BASE][0], frame, t)
            if x is None:
                continue
            for name, (engine, values, ms) in settings.items():
                start = monotonic()
                features = engine.infer(frame, detector._landmarker.points, obs.features)
                if features is not None and np.isfinite(features).all():
                    values.append(np.asarray(features).reshape(-1))
                    ms.append((monotonic() - start) * 1000)
        if not args.video:
            print("capture", seq, frame.shape, round(fps, 2), "fps")
        for name, (_, values, ms) in settings.items():
            print(name, len(values), "finite outputs", end=" ")
            if values:
                print(
                    "dim",
                    len(values[0]),
                    "varying columns",
                    int((np.ptp(values, axis=0) > 1e-7).sum()),
                    "adapter median ms",
                    round(float(np.median(ms)), 3),
                )
            else:
                print("NO INFERENCE")
    finally:
        if args.video:
            src.release()
        else:
            src.stop.set()
            src.join(3)
        detector.close()
        for engine, _, _ in settings.values():
            engine.close()


if __name__ == "__main__":
    main()
