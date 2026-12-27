"""Explicit live test: sequentially open real engines through the GUI. No recording."""

import argparse
from time import monotonic
from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QTest
from .__main__ import Lab
from .runtime import BASE, OV, GF


def wait(condition, timeout):
    deadline = monotonic() + timeout
    while not condition():
        if monotonic() > deadline:
            raise TimeoutError("Истекло время проверки камеры")
        QTest.qWait(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, required=True)
    args = parser.parse_args()
    app = QApplication([])
    lab = Lab()
    lab.show()
    app.processEvents()
    try:
        lab.camera.setValue(args.camera)
        for name in (BASE, OV, GF, BASE):
            lab.engine.setCurrentText(name)
            lab.toggle.click()
            wait(lambda: lab.worker is None or lab.latest is not None and lab.latest.seq >= 15, 25)
            if not lab.worker:
                print(name, "ERROR:", lab.status.text())
                continue
            print(
                name,
                lab.latest.seq,
                "frames; last valid:",
                lab.latest.features is not None,
                "preview:",
                not lab.image.pixmap().isNull(),
                flush=True,
            )
            worker = lab.worker
            lab.toggle.click()
            wait(lambda: lab.worker is None, 6)
            if worker.capture.is_alive():
                raise RuntimeError("Видеозахват не остановился")
    finally:
        lab.close()


if __name__ == "__main__":
    main()
