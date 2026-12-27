"""Create a source ZIP by allowlist, without weights, local settings or recordings."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys

root = Path(__file__).resolve().parents[1]
lab = root / "gaze_engine_lab"
base = root / "gaze_desktop"


def build(destination):
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as out:
        for path in sorted(lab.iterdir()):
            if path.suffix.lower() in (".py", ".cmd", ".md") or path.name == "requirements.txt":
                out.write(path, path.relative_to(root))
        for file in (
            "__init__.py",
            "vision.py",
            "camera_controls.py",
            "calibration.py",
            "models.py",
        ):
            out.write(base / file, "gaze_desktop/" + file)
        out.writestr("Start.cmd", '@echo off\r\ncall "%~dp0gaze_engine_lab\\Start.cmd" %*\r\n')
        out.writestr(
            "Research-GazeFollower.cmd",
            '@echo off\r\ncall "%~dp0gaze_engine_lab\\Research-GazeFollower.cmd"\r\n',
        )
        out.write(lab / "README.md", "README.md")


if __name__ == "__main__":
    build(sys.argv[1])
