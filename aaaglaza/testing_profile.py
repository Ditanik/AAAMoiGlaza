"""Общий временный профиль для тестов интерфейса."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import app


@contextmanager
def temporary_profile():
    with TemporaryDirectory() as folder:
        paths = {key: Path(folder) / getattr(app, key).name
                 for key in ("CONFIG_PATH", "CAL_PATH", "PERSONAL_PATH", "USAGE_PATH")}
        with patch.multiple(app, **paths):
            yield
