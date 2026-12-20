#!/usr/bin/env python3
"""Тест потока калибровки без камеры (QT_QPA_PLATFORM=offscreen).

Проверяет новую схему «на каждой точке: сбор → пауза gap → проверка»:
1) все фазы проходят: intro, 20×(fit→gap→val), 4 промежуточные val, отчёт;
2) gap действительно случается (взгляд отрывается от точки);
3) честный гейт (до слияния) ≥85% на синтетической карте;
4) после отчёта модель уточнена: 20 fit + 24 val = 44 якоря, роли в JSON;
5) calibration.json сохранён с format_version=5 и ролями.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

import app as appmod
from app_config import Config


class _FakeBtn:
    def __init__(self, label: str, role) -> None:
        self.label = label
        self.role = role


class _FakeMessageBox:
    """Заглушка модального окна отчёта (exec не блокирует)."""

    class Icon:
        Information = 1
        Warning = 2

    class ButtonRole:
        RejectRole = 0
        AcceptRole = 1

    shown: list[str] = []

    def __init__(self, *a, **k) -> None:
        self._btns: list[_FakeBtn] = []
        self._text = ""

    @staticmethod
    def warning(*a, **k) -> None:
        _FakeMessageBox.shown.append(f"WARNING:{a[1] if len(a) > 1 else ''}")

    def setWindowTitle(self, t: str) -> None:
        self._title = t

    def setIcon(self, *a) -> None:
        pass

    def setText(self, t: str) -> None:
        self._text = t
        _FakeMessageBox.shown.append(t)

    def addButton(self, label: str, role) -> _FakeBtn:
        b = _FakeBtn(label, role)
        self._btns.append(b)
        return b

    def setDefaultButton(self, *a) -> None:
        pass

    def exec(self) -> None:
        pass

    def clickedButton(self):
        for b in self._btns:
            if b.role == _FakeMessageBox.ButtonRole.AcceptRole:
                return b
        return self._btns[0] if self._btns else None


def main() -> None:
    app = QApplication.instance() or QApplication([])
    appmod.QMessageBox = _FakeMessageBox

    with tempfile.TemporaryDirectory() as td:
        appmod.CAL_PATH = Path(td) / "calibration.json"

        win = appmod.AppWindow(Config(), force_calib=True, no_camera=True)
        win.timer.stop()
        assert win.state == "calib", win.state
        assert len(appmod.CAL_ORDER) == 20
        assert len(set(appmod.CAL_ORDER)) == 20
        assert win.calibrator.model == "poly2ridge", win.calibrator.model
        assert win.calibrator.format_version == 5
        targets = [win.cal_target_px(i) for i in range(20)]
        assert len({x for x, y in targets}) == 5
        assert len({y for x, y in targets}) == 4
        assert all(0 < x < win.width() and 0 < y < win.height() for x, y in targets)

        dt = 50
        seen: dict[str, int] = {}
        target_seen: set[tuple[int, int]] = set()
        iterations = 0
        while not (win.cal_phase == "report" and win.state != "calib"):
            if win.cal_phase == "collect" and win.calib_widget.target:
                # Синтетическая «истинная карта»: признаки = норм. координаты цели
                tx, ty = win.calib_widget.target
                w = win.width() or 800
                h = win.height() or 600
                fx, fy = tx / w, ty / h
                win.smooth = (fx, fy, 0.0, 0.5, 0.5)
                target_seen.add((round(tx), round(ty)))
            seen[win.cal_phase] = seen.get(win.cal_phase, 0) + 1
            win.tick_calibration(dt)
            iterations += 1
            if iterations % 20 == 0:
                app.processEvents()
            assert iterations < 5000, f"поток не завершился: {seen}"

        app.processEvents()

        # 1) Все фазы прошли, gap — 20 раз (после каждой точки сбора)
        assert seen.get("intro", 0) >= 1, seen
        assert seen.get("gap", 0) >= 20, f"gap не случился: {seen}"
        assert win.state == "keys", f"после отчёта — клавиатура: {win.state}"

        # 2) Проверка собрала 24 точки, сэмплы — сырые списки (для слияния)
        assert len(win._val_buf) == 24, len(win._val_buf)
        for samples, sx, sy in win._val_buf:
            assert isinstance(samples, list) and len(samples) >= 5, len(samples)
            assert isinstance(samples[0], tuple) and len(samples[0]) == 4

        # 3) Гейт (честный, до слияния) ≥85%
        stats = win.calibrator.stats
        assert stats is not None, "stats не выставлены"
        assert stats.loo_hit_rate >= 0.85, (
            f"гейт {stats.loo_hit_rate:.0%} < 85%: "
            f"mean={stats.mean_err_px:.0f} max={stats.max_err_px:.0f}"
        )

        # 4) Модель уточнена: повторные замеры сетки усреднены с якорями
        #    (20 fit + 4 промежуточные val = 24 точки), а не продублированы
        pts = win.calibrator.points
        roles = [p.role for p in pts]
        assert len(pts) == 24, len(pts)
        assert roles[:20] == ["fit"] * 20, roles[:20]
        assert roles[20:] == ["val"] * 4, roles[20:]
        assert len(pts[0].samples) > 30, len(pts[0].samples)  # сбор + повторный замер
        assert win.calibrator.is_trained

        # 5) JSON: version=5 (ridge-модель), роли, 24 точки
        data = json.loads(appmod.CAL_PATH.read_text(encoding="utf-8"))
        assert data["version"] == 5, data["version"]
        assert len(data["points"]) == 24, len(data["points"])
        assert data["model"] == "poly2ridge", data.get("model")
        assert data["coef"] is not None, "коэффициенты должны сохраняться"
        assert all("role" in p for p in data["points"])
        assert len(target_seen) == 24, len(target_seen)
        assert [p["role"] for p in data["points"]][20:] == ["val"] * 4

        # Отчёт показан и содержит вердикт
        joined = "\n".join(_FakeMessageBox.shown)
        assert "Точность" in joined, joined

        win.close()

    print("ВСЕ ТЕСТЫ ПОТОКА КАЛИБРОВКИ ПРОШЛИ ✓")


if __name__ == "__main__":
    main()

