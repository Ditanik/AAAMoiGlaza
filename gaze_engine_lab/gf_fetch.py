"""Download only the verified stock GazeFollower 1.1.1 MGazeNet weights."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MODEL_PATH = Path.home() / ".gaze-engine-lab" / "gazefollower-1.1.1-base.mnn"
MODEL_SIZE = 6_245_556
MODEL_HASH = "2f96b95275fe6d7b79e98df3237ebb96e15ef5522c96968f08167da7e1954a96"
MODEL_URL = (
    "https://raw.githubusercontent.com/GanchengZhu/GazeFollower/"
    "2c06eb53d502eb38ed85e1eac8aac41f0c842754/gazefollower/res/model_weights/base.mnn"
)


def _verified(data):
    return len(data) == MODEL_SIZE and sha256(data).hexdigest() == MODEL_HASH


def model_path():
    """Return the cache path after validating the contents, without networking."""
    try:
        with MODEL_PATH.open("rb") as stream:
            data = stream.read(MODEL_SIZE + 1)
    except FileNotFoundError:
        raise FileNotFoundError(
            "Нет весов GazeFollower 1. Запустите python -m gaze_engine_lab.gf_fetch."
        ) from None
    if not _verified(data):
        raise ValueError(
            "Неверные веса GazeFollower 1. Запустите python -m gaze_engine_lab.gf_fetch."
        )
    return MODEL_PATH


def fetch():
    """Populate or repair the local cache after checking the download."""
    try:
        return model_path()
    except (FileNotFoundError, ValueError):
        pass

    with urlopen(MODEL_URL, timeout=40) as response:
        data = response.read(MODEL_SIZE + 1)
    if not _verified(data):
        raise ValueError("Размер или SHA-256 скачанных весов GazeFollower 1 не совпадает.")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=MODEL_PATH.parent, delete=False) as stream:
        staged = Path(stream.name)
    try:
        staged.write_bytes(data)
        staged.replace(MODEL_PATH)
    finally:
        staged.unlink(missing_ok=True)
    return MODEL_PATH


if __name__ == "__main__":
    print(fetch())
