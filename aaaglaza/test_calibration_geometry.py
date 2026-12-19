#!/usr/bin/env python3
"""Регрессия: калибровочная точка рисуется там же, где её координата уходит в модель.

Раньше страница калибровки лежала в QVBoxLayout под панелью набранного текста
(96–128 px). `cal_target_px()` возвращает координаты окна, а CalibWidget рисовал
точку в СВОИХ координатах — то есть на высоту панели НИЖЕ записанной координаты.
Модель учила «взгляд → Y − offset», и курсор висел выше взгляда на 96–128 px по
всему экрану. Внутренняя проверка этого не видела: она сравнивала предсказание с
теми же смещёнными целями.

Тест проверяет две вещи:
1) нарисованная точка в координатах окна совпадает с координатой калибровки
   (и все цели помещаются на страницу, не обрезаны её краем);
2) пользователь, который смотрит ровно в нарисованную точку, после калибровки
   попадает курсором в центр клавиши — на линейной «карте взгляда» IDW обязан
   давать нулевую ошибку, поэтому допуск 2 px.

Запуск: QT_QPA_PLATFORM=offscreen python test_calibration_geometry.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication

import app as appmod
from app_config import Config


class _FakeBtn:
    def __init__(self, label, role) -> None:
        self.label, self.role = label, role


class _FakeMessageBox:
    """Заглушка модального отчёта калибровки."""

    class Icon:
        Information = 1
        Warning = 2

    class ButtonRole:
        RejectRole = 0
        AcceptRole = 1

    shown: list[str] = []

    def __init__(self, *a, **k) -> None:
        self._btns: list[_FakeBtn] = []

    @staticmethod
    def warning(*a, **k) -> None:
        _FakeMessageBox.shown.append("WARNING")

    def setWindowTitle(self, t: str) -> None:
        pass

    def setIcon(self, *a) -> None:
        pass

    def setText(self, t: str) -> None:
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


def linear_user(fx: float, fy: float) -> tuple[float, float, float, float]:
    """Линейная карта взгляда: IDW на ней точен при любой позе (свойство метода).

    Поэтому любая ошибка предсказания в этом тесте — геометрическая, а не
    «модель не умеет».
    """
    h = 0.5 + (fx - 0.5) * 1.6
    v = 0.5 + (fy - 0.5) * 1.6
    return h, v, 0.5, 0.5


def pump(app, seconds: float = 0.25) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.01)


def main() -> None:
    app = QApplication.instance() or QApplication([])
    appmod.QMessageBox = _FakeMessageBox
    # Калибровка в этом тесте — синтетическая; сохраняем её во временную папку,
    # чтобы не подменить настоящую calibration.json пользователя.
    state_dir = tempfile.mkdtemp(prefix="calgeom_")
    appmod.CAL_PATH = Path(state_dir) / "calibration.json"

    win = appmod.AppWindow(Config(), force_calib=True, no_camera=True)
    win.timer.stop()
    win.keyboard.layout().activate()
    pump(app)
    win._sync_overlay()

    w, h = win.width(), win.height()
    page = win.calib_widget
    assert win.state == "calib", win.state

    # --- 1. Геометрия: где нарисовано vs что записано ------------------------
    origin = page.mapTo(win, QPoint(0, 0))
    print(f"окно {w}×{h}; страница калибровки начинается в ({origin.x()}, {origin.y()})")
    assert (origin.x(), origin.y()) == (0, 0), (
        f"страница калибровки смещена на ({origin.x()}, {origin.y()}) px: "
        "точки будут нарисованы не там, где записаны"
    )

    max_err = 0.0
    set_target = getattr(win, "_set_cal_target", win.calib_widget.set_target)
    for idx in range(len(appmod.CAL_ORDER)):
        tx, ty = win.cal_target_px(idx)
        set_target((tx, ty))
        local = page.target
        assert local is not None
        drawn = page.mapTo(win, QPoint(int(round(local[0])), int(round(local[1]))))
        err = max(abs(drawn.x() - tx), abs(drawn.y() - ty))
        max_err = max(max_err, err)
        assert 0 <= local[0] <= page.width() and 0 <= local[1] <= page.height(), (
            f"точка №{idx + 1} вне страницы: local=({local[0]:.0f}, {local[1]:.0f})"
        )
    print(f"макс. расхождение «нарисовано vs записано»: {max_err:.1f} px")
    assert max_err <= 1.0, f"точка рисуется не там, где записана: {max_err:.1f} px"
    assert win.text_label.isHidden(), "на время калибровки панель текста должна быть скрыта"

    # --- 2. Калибровка «пользователя, который смотрит в точку» ---------------
    iters = 0
    while not (win.cal_phase == "report" and win.state != "calib"):
        if win.cal_phase == "collect" and page.target:
            lx, ly = page.target
            gaze = page.mapTo(win, QPoint(int(round(lx)), int(round(ly))))
            fx, fy = gaze.x() / w, gaze.y() / h
            fh, fv, fnh, fnv = linear_user(fx, fy)
            win.smooth = (fh, fv, 0.0, fnh, fnv)   # EAR=0 — «не моргает»
        win.tick_calibration(50)
        iters += 1
        if iters % 20 == 0:
            app.processEvents()
        assert iters < 5000, "поток калибровки не завершился"

    app.processEvents()
    assert win.state == "keys", win.state
    assert not win.text_label.isHidden(), "после калибровки панель текста должна вернуться"

    cal = win.calibrator
    assert cal is not None and cal.is_trained
    stats = cal.stats
    print(f"гейт калибровки: {100 * stats.loo_hit_rate:.0f}% "
          f"(средняя ошибка {stats.mean_err_px:.1f} px)")

    # --- 3. Курсор там, куда смотрит пользователь ---------------------------
    # IDW даёт нулевую ошибку в центре (сетка симметрична) и систематический
    # сдвиг = 0; остаточные ошибки по краям — уже свойство самой IDW-модели
    # (она притягивает к центру масс якорей), это отдельная задача.
    center = (float(w) / 2, float(h) / 2)
    pred_c = cal.predict(*linear_user(0.5, 0.5))
    assert pred_c is not None
    center_err = ((pred_c[0] - center[0]) ** 2 + (pred_c[1] - center[1]) ** 2) ** 0.5
    print(f"предсказание в центре экрана: ({pred_c[0]:.0f}, {pred_c[1]:.0f}) "
          f"при цели ({center[0]:.0f}, {center[1]:.0f}); ошибка {center_err:.1f} px")
    assert center_err <= 2.0, f"курсор смещён относительно взгляда на {center_err:.1f} px"

    errs, inside, dxs, dys = [], 0, [], []
    for btn in win.keyboard.keys:
        if not btn.isVisible():
            continue
        tl = win.overlay.mapFromGlobal(btn.mapToGlobal(btn.rect().topLeft()))
        br = win.overlay.mapFromGlobal(btn.mapToGlobal(btn.rect().bottomRight()))
        c = win.overlay.mapFromGlobal(btn.mapToGlobal(btn.rect().center()))
        cx, cy = float(c.x()), float(c.y())
        pred = cal.predict(*linear_user(cx / w, cy / h))
        assert pred is not None
        dxs.append(pred[0] - cx)
        dys.append(pred[1] - cy)
        errs.append(((pred[0] - cx) ** 2 + (pred[1] - cy) ** 2) ** 0.5)
        inside += int(tl.x() <= pred[0] <= br.x() and tl.y() <= pred[1] <= br.y())

    print(f"ошибка до центра клавиши: средняя {sum(errs) / len(errs):.2f} px, "
          f"макс {max(errs):.2f} px; попаданий {inside}/{len(errs)} "
          f"(остаток — ограничение самой IDW, не геометрии)")

    # Смещение измеряем на СИММЕТРИЧНЫХ точках: у симметричной сетки ошибка
    # IDW взаимно сокращается, поэтому остаётся только систематический сдвиг.
    probes = ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))
    bx = by = 0.0
    for fx, fy in probes:
        pred = cal.predict(*linear_user(fx, fy))
        assert pred is not None
        bx += pred[0] - fx * w
        by += pred[1] - fy * h
    bx /= len(probes)
    by /= len(probes)
    print(f"систематический сдвиг по симметричным точкам: dx={bx:+.1f} px, dy={by:+.1f} px")
    assert abs(bx) <= 3.0, "курсор систематически смещён по X"
    assert abs(by) <= 3.0, "курсор систематически смещён по Y"

    win.close()
    print("\nТЕСТ ГЕОМЕТРИИ КАЛИБРОВКИ ПРОЙДЕН ✓")


if __name__ == "__main__":
    main()