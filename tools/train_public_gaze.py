"""Offline research only. See gaze_engine_lab/PRETRAIN.md. Run from lab/."""
import argparse
import hashlib
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gaze_engine_lab.camera import face_model
from gaze_engine_lab.personal import PersonalEngine
from gaze_desktop.vision import VisionPipeline


class StillDetector:
    """Unrelated images must not be interpreted as adjacent video frames."""
    def __init__(self):
        from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
        from mediapipe.tasks.python import BaseOptions
        self.detector = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_model())),
            min_face_detection_confidence=.55, min_face_presence_confidence=.55,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True))

    def detect_for_video(self, image, timestamp):
        return self.detector.detect(image)

    def close(self):
        self.detector.close()


def extract(archive, dest, limit, skip=0):
    from scipy.io import loadmat
    with archive.open('rb') as f:
        if hashlib.file_digest(f,'md5').hexdigest() != 'dcd051b577c55701e143957edac8be51':
            raise ValueError("Expected DaRUS 198951, MPIIFaceGaze V1")
    pipe = VisionPipeline(face_model())
    pipe.close()
    pipe._landmarker = StillDetector()
    rng = np.random.default_rng(42)
    samples = []
    try:
        with ZipFile(archive) as z:
            names = set(z.namelist())
            for subject in range(15):
                sid = f"p{subject:02d}"
                ann = next(s for s in names if s.endswith(f"{sid}/{sid}.txt"))
                folder = ann.rsplit('/',1)[0]+'/'
                size = next(s for s in names if s.startswith(folder) and s.lower().endswith("creensize.mat"))
                mat = loadmat(io.BytesIO(z.read(size)),squeeze_me=True)
                screen = np.array([mat['width_pixel'], mat['height_pixel']],float)
                lines = z.read(ann).decode().splitlines()
                unique = {line.split()[0]:line.split()[1:3] for line in lines if line.strip()}
                count = 0
                for path in rng.permutation(list(unique))[skip:skip+limit]:
                    xy = np.asarray(unique[path],float)/screen
                    if not np.all((0 <= xy) & (xy <= 1)):
                        continue
                    raw = z.read(folder+path.replace('\\','/'))
                    image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                    pipe._open_aperture = [.24,.24]
                    obs = pipe.process(PersonalEngine.prepare(image),preview=False)
                    if obs.features is not None and np.isfinite(obs.features).all():
                        samples.append([subject,*obs.features,*xy])
                        count += 1
                print(sid,count,flush=True)
    finally:
        pipe.close()
    np.save(dest,np.asarray(samples,float),allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("features",type=Path)
    parser.add_argument("--limit",type=int,default=600)
    parser.add_argument("--skip",type=int,default=0)
    args = parser.parse_args()
    extract(args.archive,args.features,args.limit,args.skip)
