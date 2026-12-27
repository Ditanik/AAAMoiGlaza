import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from . import replay_video
from .vision import Observation


class ReplayVideoTests(unittest.TestCase):
    def test_video_replay_uses_file_times_and_counts_missing_features(self):
        class Capture:
            cursor = 0
            released = False

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FPS:
                    return 20
                return [0, 60, 60, 180][self.cursor - 1]

            def read(self):
                if self.cursor == 4:
                    return False, None
                self.cursor += 1
                return True, np.full((2, 2, 3), self.cursor, dtype=np.uint8)

            def release(self):
                self.released = True

        class Pipeline:
            closed = False

            def process(self, frame, timestamp, preview):
                accepted = frame[0, 0, 0] == 1
                features = (0.5,) * 10 if accepted else None
                return Observation(timestamp, features, 1 if accepted else 0, False,
                                   "ok" if accepted else "missing", processing_ms=5)

            def close(self):
                self.closed = True

        capture, pipeline = Capture(), Pipeline()
        observed = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.mp4"
            path.touch()
            with patch.object(replay_video.cv2, "VideoCapture", return_value=capture), \
                    patch.object(replay_video, "VisionPipeline", return_value=pipeline):
                report = replay_video.replay_video(path, 3, on_frame=lambda i, o: observed.append((i, o)))

        self.assertEqual(report["source"], "fixture")
        self.assertEqual(report["frames"], 3)
        self.assertEqual(report["usable_frames"], 1)
        self.assertEqual(report["longest_gap_frames"], 2)
        self.assertEqual(report["timestamp_fallbacks"], 1)
        self.assertEqual(report["processing_ms_p95"], 5)
        self.assertEqual([index for index, _ in observed], [0, 1, 2])
        first = observed[0][1].timestamp
        self.assertAlmostEqual(observed[1][1].timestamp - first, .060, places=5)
        self.assertAlmostEqual(observed[2][1].timestamp - first, .110, places=5)
        self.assertTrue(capture.released)
        self.assertTrue(pipeline.closed)


if __name__ == "__main__":
    unittest.main()
