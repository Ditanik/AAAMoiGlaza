"""Открытие веб-камеры: подбор бэкенда и поиск рабочего устройства.

Две проблемы Windows, из-за которых «камера не работает»:

1. OpenCV по умолчанию использует MSMF. С частью USB-камер (например,
   DV20 USB CAMERA) MSMF «открывает» устройство, но кадры не отдаёт: read()
   зависает на ~10 с и возвращает False. DSHOW на тех же камерах работает,
   поэтому на Windows сначала пробуем DSHOW.
2. Камера может открыться и даже отдавать кадры — но полностью чёрные
   (закрыта шторка, сломан драйвер, виртуальная камера). Такое устройство
   нельзя считать рабочим: лицо в чёрном кадре не найдётся никогда.
   Поэтому проверяем среднюю яркость кадра и, если камера «слепая», ищем
   другую среди соседних индексов.

`isOpened() == True` само по себе ничего не доказывает — рабочей считается
только камера, отдавшая непустой кадр.
"""

from __future__ import annotations

import sys
import time

import cv2

# Сколько первых кадров ждать от камеры (некоторые USB-камеры «просыпаются»)
_WARMUP_READS = 5
_WARMUP_SLEEP = 0.03
# Средняя яркость ниже этого порога = «слепой» кадр (закрытая шторка и т.п.)
_BLACK_MEAN = 2.0
# Сколько индексов просматривать, если у основной камеры чёрный кадр
_MAX_INDEX = 5


def _backends() -> list[tuple[str, int]]:
    """Порядок бэкендов: на Windows DSHOW первым (MSMF может зависать)."""
    if sys.platform.startswith("win"):
        return [
            ("DSHOW", cv2.CAP_DSHOW),
            ("MSMF", cv2.CAP_MSMF),
            ("ANY", cv2.CAP_ANY),
        ]
    return [("ANY", cv2.CAP_ANY)]


def _first_frame(cap, attempts: int = _WARMUP_READS):
    """Первый пришедший кадр или None."""
    for _ in range(attempts):
        try:
            ok, frame = cap.read()
        except Exception:  # noqa: BLE001
            return None
        if ok and frame is not None:
            return frame
        time.sleep(_WARMUP_SLEEP)
    return None


def _open_index(index: int, width: int | None, height: int | None):
    """(cap, первый кадр, имя бэкенда) или (None, None, None)."""
    for name, backend in _backends():
        try:
            cap = cv2.VideoCapture(index, backend)
        except Exception:  # noqa: BLE001 — бэкенд может быть недоступен
            continue
        if not cap.isOpened():
            cap.release()
            continue
        if width and height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        frame = _first_frame(cap)
        if frame is not None:
            return cap, frame, name
        cap.release()
    return None, None, None


def _is_black(frame) -> bool:
    return float(frame.mean()) < _BLACK_MEAN


def _describe(cap) -> str:
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return f"{w}×{h}"


def open_camera(index: int, width: int | None = None, height: int | None = None,
                verbose: bool = True, allow_fallback: bool = True):
    """Открывает камеру, которая реально отдаёт непустые кадры.

    Если у камеры `index` кадр чёрный (или её нет), при allow_fallback=True
    пробуются соседние индексы. Возвращает VideoCapture или None.
    """
    cap, frame, backend = _open_index(index, width, height)
    if cap is not None:
        if not _is_black(frame):
            if verbose:
                print(f"[камера] #{index}: бэкенд {backend}, {_describe(cap)}", flush=True)
            return cap
        if verbose:
            print(f"[камера] #{index}: чёрный кадр (яркость {frame.mean():.1f}) — "
                  "проверьте шторку/драйвер, ищу другую камеру", flush=True)
        cap.release()
    elif verbose:
        print(f"[камера] #{index}: не открылась", flush=True)

    if not allow_fallback:
        return None
    for i in range(_MAX_INDEX):
        if i == index:
            continue
        cap, frame, backend = _open_index(i, width, height)
        if cap is None:
            continue
        if not _is_black(frame):
            if verbose:
                print(f"[камера] использую #{i}: бэкенд {backend}, {_describe(cap)}, "
                      f"яркость {frame.mean():.1f}", flush=True)
            return cap
        cap.release()
    return None


def scan_cameras(max_index: int = _MAX_INDEX) -> list[dict]:
    """Проверяет индексы камер и возвращает отчёт по каждой."""
    rows: list[dict] = []
    for i in range(max_index):
        cap, frame, backend = _open_index(i, None, None)
        if cap is None:
            rows.append({"index": i, "ok": False, "backend": None,
                         "size": None, "mean": None, "reason": "не открылась"})
            continue
        mean = float(frame.mean())
        size = _describe(cap)
        cap.release()
        ok = mean >= _BLACK_MEAN
        rows.append({"index": i, "ok": ok, "backend": backend, "size": size,
                     "mean": mean, "reason": "" if ok else "чёрный кадр"})
    return rows