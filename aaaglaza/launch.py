"""Запуск Windows с автоматическим выбором камеры."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("app", "collector", "incubator"),
                        default="app", help="incubator saves eye crops locally")
    args = parser.parse_args()
    from camera_pick import find_camera
    index, name = find_camera()
    if index < 0:
        parser.error("Рабочая камера не найдена")
    print(f"Камера {index}: {name}", flush=True)
    script = Path(__file__).with_name(args.mode + ".py")
    return subprocess.call([sys.executable, str(script), "--camera", str(index)])


if __name__ == "__main__":
    sys.exit(main())
