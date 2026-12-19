#!/usr/bin/env python3
"""Выбор камеры: бэкенд, «слепой» (чёрный) кадр и запасной индекс.

Проверяем на фейковом cv2 (без железа):
1) кадры идут через DSHOW — берём DSHOW и другие бэкенды не трогаем;
2) DSHOW открылся, но кадры чёрные — камера закрывается, берётся следующая;
3) камера #0 не открылась — берём #1;
4) не работает ничего — None, все дескрипторы закрыты;
5) без fallback «слепая» камера остаётся None;
6) scan_cameras показывает, какие индексы рабочие.

Запуск: python test_camera_backend.py
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

import gaze.camera as cam


class FakeCap:
    def __init__(self, index: int, backend: int, opens: bool, works: bool, bright: bool) -> None:
        self.index = index
        self.backend = backend
        self.opens = opens
        self.works = works
        self.bright = bright
        self.released = False
        self.reads = 0

    def isOpened(self) -> bool:
        return self.opens and not self.released

    def read(self):
        self.reads += 1
        if self.released or not self.works:
            return False, None
        value = 200 if self.bright else 0
        return True, np.full((8, 8, 3), value, dtype=np.uint8)

    def set(self, *_a) -> bool:
        return True

    def get(self, _prop) -> float:
        return 640.0

    def release(self) -> None:
        self.released = True


class FakeCV2:
    CAP_DSHOW = 10
    CAP_MSMF = 20
    CAP_ANY = 0
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4

    def __init__(self, table: dict[int, tuple[bool, bool, bool]]) -> None:
        # index -> (opens, works, bright)
        self.table = table
        self.created: list[FakeCap] = []

    def VideoCapture(self, index: int, backend: int):
        opens, works, bright = self.table.get(index, (False, False, False))
        cap = FakeCap(index, backend, opens, works, bright)
        self.created.append(cap)
        return cap


def with_fake(table, fn, fallback=True):
    old_cv2, old_sys, old_sleep = cam.cv2, cam.sys, cam._WARMUP_SLEEP
    fake = FakeCV2(table)
    cam.cv2 = fake                     # type: ignore[assignment]
    cam.sys = SimpleNamespace(platform="win32")  # type: ignore[assignment]
    cam._WARMUP_SLEEP = 0.0
    try:
        return fn(fake)
    finally:
        cam.cv2, cam.sys, cam._WARMUP_SLEEP = old_cv2, old_sys, old_sleep


def main() -> None:
    # 1. DSHOW работает — берём его, остальные бэкенды не трогаем
    def case1(fake):
        cap = cam.open_camera(0, verbose=False)
        assert cap is not None and cap.index == 0
        assert cap.backend == fake.CAP_DSHOW
        assert [c.backend for c in fake.created] == [fake.CAP_DSHOW], fake.created
        return "DSHOW первым, без лишних попыток"

    print("[1]", with_fake({0: (True, True, True)}, case1), "— OK")

    # 2. Камера #0 открылась, но кадр чёрный → закрываем и берём #1
    def case2(fake):
        cap = cam.open_camera(0, verbose=False)
        assert cap is not None and cap.index == 1, cap.index
        first = [c for c in fake.created if c.index == 0]
        assert first and all(c.released for c in first), "слепую камеру надо закрыть"
        return "чёрная #0 закрыта, выбрана #1"

    print("[2]", with_fake({0: (True, True, False), 1: (True, True, True)}, case2), "— OK")

    # 3. #0 вообще не открылась → #1
    def case3(fake):
        cap = cam.open_camera(0, verbose=False)
        assert cap is not None and cap.index == 1
        return "#0 недоступна, выбрана #1"

    print("[3]", with_fake({1: (True, True, True)}, case3), "— OK")

    # 4. Ничего не работает → None, все закрыты
    def case4(fake):
        cap = cam.open_camera(0, verbose=False)
        assert cap is None
        assert all(c.released for c in fake.created)
        return "None, все дескрипторы закрыты"

    print("[4]", with_fake({}, case4), "— OK")

    # 5. Без fallback «слепая» камера не подменяется другой
    def case5(fake):
        cap = cam.open_camera(0, verbose=False, allow_fallback=False)
        assert cap is None
        assert all(c.index == 0 for c in fake.created), "fallback не должен искать другие"
        return "allow_fallback=False соблюдён"

    print("[5]", with_fake({0: (True, True, False), 1: (True, True, True)}, case5), "— OK")

    # 6. Скан камер
    def case6(fake):
        rows = cam.scan_cameras()
        assert len(rows) == cam._MAX_INDEX
        assert rows[0]["ok"] is False and rows[0]["reason"] == "чёрный кадр"
        assert rows[1]["ok"] is True and rows[1]["backend"] == "DSHOW"
        assert rows[2]["ok"] is False and rows[2]["reason"] == "не открылась"
        return "scan_cameras отличает рабочую/чёрную/отсутствующую"

    print("[6]", with_fake({0: (True, True, False), 1: (True, True, True)}, case6), "— OK")

    print("\nТЕСТ ВЫБОРА КАМЕРЫ ПРОЙДЕН ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())