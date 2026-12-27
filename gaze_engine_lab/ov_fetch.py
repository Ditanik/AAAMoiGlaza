"""Verify and install the official Open Model Zoo FP32 IR in the local cache."""

import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen


MODEL_NAME = "gaze-estimation-adas-0002"
PRECISION = "FP32"
# Open Model Zoo 2024.6.0 models/intel/gaze-estimation-adas-0002/model.yml
_FILES = {
    ".xml": (
        68724,
        "2c70fa1448aa923869b96848f1d218ac2efab5f718a57b486d7256c46853726fde71"
        "e3165398458e973200612e17529c",
    ),
    ".bin": (
        7529380,
        "044e39075331a7e5b3a7da7a39ccc40defda03326375295aa091b273e7395b3ab9"
        "2db076d7828b9a68795fd496b572c8",
    ),
}
_SOURCE = (
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/"
    f"2023.0/models_bin/1/{MODEL_NAME}/{PRECISION}"
)


def model_path():
    return Path.home() / ".gaze-engine-lab" / MODEL_NAME / PRECISION / f"{MODEL_NAME}.xml"


def _verified(path, size, checksum):
    try:
        with path.open("rb") as stream:
            return (
                os.fstat(stream.fileno()).st_size == size
                and hashlib.file_digest(stream, "sha384").hexdigest() == checksum
            )
    except FileNotFoundError:
        return False


def _install(path, size, checksum):
    with urlopen(f"{_SOURCE}/{path.name}", timeout=60) as response:
        data = response.read(size + 1)
    if len(data) != size or hashlib.sha384(data).hexdigest() != checksum:
        raise ValueError(f"{path.name}: size or SHA-384 differs from the official manifest")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verified_model(*, download=False):
    xml = model_path()
    for suffix, (size, checksum) in _FILES.items():
        path = xml.with_suffix(suffix)
        if _verified(path, size, checksum):
            continue
        if not download:
            raise RuntimeError(
                f"Нет проверенного файла {path}. Выполните python -m gaze_engine_lab.ov_fetch."
            )
        _install(path, size, checksum)
    return xml


if __name__ == "__main__":
    print(verified_model(download=True))
