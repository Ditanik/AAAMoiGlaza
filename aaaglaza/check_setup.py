#!/usr/bin/env python3
"""Самопроверка окружения перед запуском трекинга взгляда.

Запуск:
    python check_setup.py            # базовая проверка
    python check_setup.py --camera 1 # проверить конкретную камеру
    python check_setup.py --seconds 5  # дольше смотреть на камеру (по умолчанию 3 с)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

OK = "  [OK]  "
FAIL = " [FAIL] "
WARN = " [!]   "


def main() -> int:
    p = argparse.ArgumentParser(description="Проверка установки «АААМоиГлаза»")
    p.add_argument("--camera", type=int, default=0, help="индекс камеры (по умолчанию 0)")
    p.add_argument("--seconds", type=float, default=3.0, help="сколько секунд тестировать камеру")
    p.add_argument("--scan", action="store_true",
                   help="проверить камеры по индексам 0..4 и показать, какая рабочая")
    args = p.parse_args()

    problems = 0
    root = Path(__file__).resolve().parent

    # 1. Версия Python
    v = sys.version_info
    if v >= (3, 10):
        print(f"{OK}Python {v.major}.{v.minor}.{v.micro}")
    else:
        print(f"{FAIL}Python {v.major}.{v.minor} — нужен 3.10 или новее")
        problems += 1

    # 2. Пакеты
    for mod, pkg in [("cv2", "opencv-python"), ("numpy", "numpy"),
                     ("mediapipe", "mediapipe"), ("PyQt6", "PyQt6")]:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            print(f"{OK}{pkg} установлен (версия {ver})")
        except ImportError:
            print(f"{FAIL}{pkg} не установлен → pip install {pkg}")
            problems += 1

    # 2а. Скан камер по запросу (--scan)
    if args.scan:
        try:
            from gaze import scan_cameras
        except ImportError as e:  # noqa: BLE001
            print(f"{FAIL}Не удалось проверить камеры: {e}")
            return 1
        rows = scan_cameras()
        ok_any = False
        for r in rows:
            if r["ok"]:
                ok_any = True
                print(f"{OK}камера #{r['index']}: {r['size']}, бэкенд {r['backend']}, "
                      f"яркость {r['mean']:.1f}")
            else:
                print(f"{FAIL}камера #{r['index']}: {r['reason']}")
        print()
        if ok_any:
            print("Рабочая камера есть. Запуск: python app.py "
                  "(рабочий индекс подхватится автоматически)")
        else:
            print("Рабочих камер нет: проверьте шторку, драйвер и доступ к камере в Windows.")
        return 0 if ok_any else 1

    # 3. Модель
    model = root / "models" / "face_landmarker.task"
    if model.exists():
        print(f"{OK}Модель face_landmarker.task ({model.stat().st_size // 1024} КБ)")
    else:
        print(f"{FAIL}Нет модели {model}")
        print("        Скачать: https://storage.googleapis.com/mediapipe-models/face_landmarker/"
              "face_landmarker/float16/1/face_landmarker.task")
        problems += 1

    # 4. Камера (если пакеты на месте)
    try:
        import cv2
        cv2_ok = True
    except ImportError:
        cv2_ok = False

    if cv2_ok:
        try:
            from gaze import open_camera

            cap = open_camera(args.camera, 1280, 720)
            if cap is None:
                print(f"{FAIL}Камера #{args.camera} не открылась, не отдаёт кадры "
                      "или показывает чёрный кадр")
                print("        Проверьте: python check_setup.py --scan")
                print("        Также: другой индекс (--camera 1), занята другой программой, "
                      "нет доступа (Windows: Конфиденциальность → Камера)")
                problems += 1
            else:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"{OK}Камера отдаёт кадры ({w}x{h})")

                # Читаем кадры и ищем лицо
                from gaze import FaceTracker, extract_eye_features

                tracker = FaceTracker(running_mode="video")
                t0 = time.perf_counter()
                frames = face_hits = 0
                last = {"dir": "-", "h": 0, "v": 0, "ear": 0}
                while time.perf_counter() - t0 < args.seconds:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    ts = int((time.perf_counter() - t0) * 1000)
                    lms = tracker.process(frame, timestamp_ms=ts)
                    frames += 1
                    if lms is not None:
                        face_hits += 1
                        f = extract_eye_features(lms, frame.shape)
                        if f:
                            last = {"dir": "-", "h": f.h_ratio, "v": f.v_ratio, "ear": f.ear}
                    # моргаем UI-прогрессом без окна
                    if frames % 30 == 0:
                        print(f"        ... кадров {frames}, лицо найдено {face_hits}", flush=True)
                tracker.release()
                cap.release()

                if frames == 0:
                    print(f"{FAIL}Камера не отдаёт кадры")
                    problems += 1
                else:
                    share = 100 * face_hits / frames
                    fps = frames / max(time.perf_counter() - t0, 1e-6)
                    if face_hits == 0:
                        print(f"{FAIL}Кадры идут ({frames}, {fps:.0f} FPS), но лицо НЕ найдено за {args.seconds} с")
                        print("        Советы: сядьте лицом к камере при хорошем освещении, "
                              "камера на уровне глаз, расстояние 40–70 см")
                        problems += 1
                    else:
                        print(f"{OK}Лицо найдено в {share:.0f}% кадров ({frames} кадров, {fps:.0f} FPS)")
                        print(f"{OK}Признаки: h={last['h']:.2f} (0.5=центр), "
                              f"v={last['v']:.2f} (0.5=линия уголков глаза), "
                              f"EAR={last['ear']:.2f} (>0.2 — глаза открыты)")
                        if fps < 15:
                            print(f"{WARN}FPS {fps:.0f} ниже 15 — закройте тяжёлые программы")
                        else:
                            print(f"{OK}FPS {fps:.0f} ≥ 15 (требование НФТ-2)")
        except Exception as e:  # noqa: BLE001
            print(f"{FAIL}Ошибка при работе с камерой: {e}")
            problems += 1

    print()
    if problems == 0:
        print("Всё готово! Запускайте:  python app.py   (или python app.py --keys)")
        return 0
    print(f"Найдено проблем: {problems}. Исправьте и запустите снова.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
