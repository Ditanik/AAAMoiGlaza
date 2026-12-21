import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication
from gaze_lab.window import LabWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Gaze Lab")
    app.setStyle("Fusion")
    app.setStyleSheet((Path(__file__).parent / "gaze_lab" / "styles.qss").read_text(encoding="utf-8-sig"))
    window = LabWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
