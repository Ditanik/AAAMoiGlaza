#!/usr/bin/env python3
"""Автопоиск рабочей веб-камеры (для кнопочных запусков).

Индексы камер в Windows плавают: внешняя вебка при переподключении может
стать 0, 1 или 2, а мёртвая встроенная остаётся первой. Поэтому «камера 0»
верить нельзя.

Стратегия:
  1) по имени устройства (pygrabber/DirectShow) предпочитаем камеру
     с «Microsoft» в названии (у Данила — Microsoft LifeCam HD-5000),
     затем любую USB-камеру без «virtual»/«виртуал» в имени;
  2) проверяем по-честному: кадры идут, средняя яркость > 10 (чёрные кадры
     = мёртвая/закрытая камера), желательно лицо в кадре;
  3) если по имени ничего — берём любой индекс с яркостью и лицом.

Камеры открываем через DirectShow (cv2.CAP_DSHOW): MSMF на этой машине
открывает LifeCam до ~47 с и после быстрого переоткрытия отдаёт чёрные
кадры (проверено 2026-12-03).

Каждая проба камеры — в ДОЧЕРНЕМ процессе с таймаутом PROBE_TIMEOUT_S:
заеденный USB-девайс (камеру занял другой процесс или она не успела
инициализироваться после подключения) может навсегда заблокировать
cv2.VideoCapture — тогда ребёнка убивает таймаут, и поиск идёт дальше
(проверено 2026-12-04).

Запуск:
    python camera_pick.py          # 1-я строка stdout — индекс (или -1),
                                   # дальше — имя выбранной камеры
    python camera_pick.py --probe N  # (внутренний режим ребёнка)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent

BRIGHT_MIN = 10.0
PROBE_FRAMES = 20          # кадров на проверку яркости (после прогрева)
WARMUP_FRAMES = 8          # первые кадры после открытия могут быть чёрными
FACE_FRAMES = 10           # кадров на поиск лица
PROBE_TIMEOUT_S = 20.0     # жёсткий предел одной пробы (убивает зависшего)
PREFER_IN_NAME = ("microsoft",)
DEMOTE_IN_NAME = ("virtual", "виртуал", "obs", "screen")


def _open_cap(idx: int):
    """Открыть камеру через DirectShow (см. докстринг модуля)."""
    return cv2.VideoCapture(idx, cv2.CAP_DSHOW)


def _device_names() -> dict[int, str]:
    """Имя камеры по индексу (DirectShow). Пусто, если pygrabber не стоит."""
    try:
        from pygrabber.dshow_graph import FilterGraph

        return dict(enumerate(FilterGraph().get_input_devices()))
    except Exception:  # noqa: BLE001
        return {}


def _brightness_ok(cap) -> bool:
    vals = []
    for i in range(WARMUP_FRAMES + PROBE_FRAMES):
        ok, frame = cap.read()
        if not ok:
            return False
        if i < WARMUP_FRAMES:
            continue              # прогрев: драйвер может отдать чёрное
        vals.append(float(frame.mean()))
        if len(vals) >= 5 and sum(vals) / len(vals) > BRIGHT_MIN:
            return True
    return sum(vals) / max(len(vals), 1) > BRIGHT_MIN


def _probe_index(idx: int, tracker, want_face: bool) -> bool:
    cap = _open_cap(idx)
    try:
        if not cap.isOpened() or not _brightness_ok(cap):
            return False
        if not want_face:
            return True
        t0 = __import__("time").time()
        for _ in range(FACE_FRAMES):
            ok, frame = cap.read()
            if not ok:
                break
            lm, _ = tracker.process_full(
                frame, timestamp_ms=int((__import__("time").time() - t0) * 1000)
            )
            if lm is not None:
                return True
        return False
    finally:
        cap.release()


def _probe_child_main(idx: int) -> int:
    """Режим ребёнка: уровень камеры этим индексом.
    0 — не камера/чёрная, 1 — яркая (без лица), 2 — яркая с лицом."""
    from gaze.tracker import FaceTracker

    tracker = FaceTracker(running_mode="video")
    try:
        if _probe_index(idx, tracker, want_face=True):
            return 2
        return 1 if _probe_index(idx, tracker, want_face=False) else 0
    finally:
        tracker.release()


def _probe_via_child(idx: int) -> int:
    """Проба в дочернем процессе с таймаутом. При недоступности subprocess —
    запасной прямой вызов (может зависнуть, но это лучше, чем ничего)."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--probe", str(idx)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=PROBE_TIMEOUT_S, cwd=str(ROOT))
        if r.returncode in (0, 1, 2):
            return r.returncode
        return 0
    except subprocess.TimeoutExpired:
        return 0                    # зависшая проба — пропускаем индекс
    except Exception:  # noqa: BLE001
        try:
            from gaze.tracker import FaceTracker

            tr = FaceTracker(running_mode="video")
            try:
                if _probe_index(idx, tr, want_face=True):
                    return 2
                return 1 if _probe_index(idx, tr, want_face=False) else 0
            finally:
                tr.release()
        except Exception:  # noqa: BLE001
            return 0


def find_camera(max_idx: int = 4) -> tuple[int, str]:
    """(индекс лучшей камеры, имя) или (-1, '')."""
    names = _device_names()

    def _pref(i: int) -> int:
        """Порядок предпочтения: Microsoft → не-виртуальная → прочие."""
        n = (names.get(i) or "").lower()
        if any(s in n for s in PREFER_IN_NAME):
            return 0
        if n and not any(s in n for s in DEMOTE_IN_NAME):
            return 1
        return 2

    order = sorted(range(max_idx), key=_pref)
    first_ok, first_level = -1, 0
    for idx in order:
        lvl = _probe_via_child(idx)
        if lvl == 2:                # яркая камера с лицом — сразу берём
            return idx, names.get(idx, f"камера {idx}")
        if lvl > first_level:       # запоминаем лучшую «запасную»
            first_ok, first_level = idx, lvl
    if first_ok >= 0:
        return first_ok, names.get(first_ok, f"камера {first_ok}")
    return -1, ""


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "--probe":
        return _probe_child_main(int(sys.argv[2]))
    idx, name = find_camera()
    print(idx)                      # 1-я строка — для bat (set /p)
    if idx >= 0:
        print(f"Камера: {name}", file=sys.stderr)
    else:
        print("Камера не найдена", file=sys.stderr)
    return 0 if idx >= 0 else 1


if __name__ == "__main__":
    sys.exit(main())
