"""On-device hand / eye overlap gate."""
from pathlib import Path
import cv2
import numpy as np


def overlaps(eyes, hands):
    # Conservative 2-D projection. Fingers may also be behind the face.
    left, right = np.asarray(eyes, dtype=float)
    radius = max(6., np.linalg.norm(right-left)*.24)
    for points in hands:
        hull = cv2.convexHull(np.asarray(points, dtype=np.float32))
        for t in (0., .25, .5, .75, 1.):
            p = left*(1-t) + right*t
            if cv2.pointPolygonTest(hull, tuple(p), True) >= -radius:
                return True
    return False


class Guard:
    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        vision = mp.tasks.vision
        opt = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(
                Path(__file__).with_name("hand_landmarker.task"))),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=.4)
        self.detector = vision.HandLandmarker.create_from_options(opt)

    def close(self):
        self.detector.close()

    def blocked(self, frame, face, timestamp):
        small = cv2.resize(frame, (384, 240))
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        result = self.detector.detect_for_video(img, timestamp)
        if face is None or not result.hand_landmarks:
            return False
        h,w = frame.shape[:2]
        def xy(p):
            return np.array([p.x*w,p.y*h])
        eyes = [(xy(face[a])+xy(face[b]))/2 for a,b in ((33,133),(362,263))]
        return overlaps(eyes, [[xy(p) for p in hand] for hand in result.hand_landmarks])
