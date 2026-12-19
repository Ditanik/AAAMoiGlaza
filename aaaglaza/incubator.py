#!/usr/bin/env python3
"""Инкубатор сэмплов: персональная модель учится в фоновой работе.

Идея: не заставлять человека подолгу смотреть в точку, а собирать метки
из обычной работы за компьютером. Три источника (все метки — точки экрана):
  click   — клики мышью: взгляд приходит к цели на 250–600 мс раньше клика,
            меткой служит медиана признаков в окне ПЕРЕД кликом;
  probe   — точки-зонды: в простое на экране на ~0.9 с появляется точка;
            если признаки в окне ПОСЛЕ появления стабильны и мышь не
            двигалась — пользователь перевёл взгляд, метка готова;
  pursuit — микро-разминка: если давно в простое и сэмплов давно не было,
            точка плавно движется 5 с (маленький Лиссажус), сэмплы — как
            в collector.py, но без fullscreen и без принуждения.

Параллельно к каждому сэмплу сохраняются кропы глаз (36×60, серые) —
сырьё для будущей модели по картинке. Каждые ~250 сэмплов персональная
модель дообучается в фоне (ridge/MLP на numpy, gaze/personal.py) и
сохраняется в personal_model.json — её сразу подхватывает app.py.

Гейз-оценщик (предобученная сеть) сюда НЕ включён намеренно: доверие
нужно заслужить — когда накопятся данные, его честно проверят как
дополнительный канал признаков и сравнят ошибку на тех же данных.

Запуск:
    python incubator.py            # камера подбирается в батнике
    python incubator.py --camera 1

Файлы:
    datasets/incubator.json        — сэмплы (px, py, f, ear, src, crop)
    datasets/crops/crop_NNNNNN.png — кропы глаз к сэмплам
    personal_model.json            — обновлённая персональная модель

Индикатор — иконка в трее: пауза, «разминка сейчас», статистика, выход.
При простое >10 мин камера сама останавливается (LED гаснет).
"""

from __future__ import annotations

import ctypes
import json
import math
import random
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DS_PATH = ROOT / "datasets" / "incubator.json"
CROPS_DIR = ROOT / "datasets" / "crops"
MODEL_PATH = ROOT / "personal_model.json"

# --- Опрос мыши/простоя и гейты стабильности (те же, что в collector.py) ---
POLL_MS = 33
EAR_MIN = 0.16
HEAD_POS_DELTA = 0.010
HEAD_ANG_DELTA = 0.05

# --- Клик-метки ---
CLICK_BACK_MS = (250, 600)        # окно признаков ДО клика (взгляд спешит)
CLICK_MIN_CURS_MOVE = 40.0        # курсор перед кликом двигался, а не «лежал»
MIN_LABEL_DIST = 60.0             # разбавляем метки, не пишем одно и то же
MIN_LABEL_GAP_S = 1.0

# --- Зонды ---
PROBE_AFTER_IDLE_S = 2.0
PROBE_VISIBLE_S = 0.9
PROBE_WINDOW_MS = (300, 900)      # признаки ПОСЛЕ появления (взгляд доезжает)
PROBE_CURSOR_MOVE_MAX = 15.0      # мышь в окне не двигалась = зонд не игнорят
PROBE_EVERY_S = 120.0             # зонд не чаще раза в 2 минуты

# --- Микро-разминка ---
DOSE_AFTER_IDLE_S = 8.0
DOSE_S = 5.0
DOSE_EVERY_S = 300.0              # не чаще раза в 5 минут
DOSE_STALE_SAMPLES_S = 180.0      # ...или если сэмплов давно не было

# --- Быт ---
REFIT_EVERY = 250                 # новых сэмплов между дообучениями
IDLE_STOP_S = 600.0               # простое 10 мин → камера спит (LED гаснет)
DOT_COLORS = ("#40c4ff", "#69f0ae", "#ffab40", "#e040fb", "#ff5252")


def _idle_seconds() -> float:
    """Сколько секунд не было ввода (мышь/клавиатура). 0 — если не вышло."""
    try:
        class LASTINPUTINFO(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

        lii = LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(LASTINPUTINFO)
        if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
            return (ctypes.windll.kernel32.GetTickCount() - lii.dwTime) / 1000.0
    except Exception:  # noqa: BLE001
        pass
    return 0.0


def _mouse_down() -> bool:
    """Левая кнопка мыши сейчас нажата?"""
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x01) & 0x8000)
    except Exception:  # noqa: BLE001
        return False


class FeatureBuffer:
    """Кольцо последних признаков + последний кроп глаз."""

    def __init__(self, keep_s: float = 4.0) -> None:
        self.keep_s = keep_s
        self.items: deque[tuple[float, tuple]] = deque()
        self.crop = None                  # np (2, 36, 60) uint8 или None

    def add(self, t_ms: float, feats: tuple, crop=None) -> None:
        self.items.append((t_ms, feats))
        if crop is not None:
            self.crop = crop
        t_min = t_ms - self.keep_s * 1000.0
        while self.items and self.items[0][0] < t_min:
            self.items.popleft()

    def window(self, t0_ms: float, t1_ms: float) -> list[tuple]:
        return [f for (t, f) in self.items if t0_ms <= t <= t1_ms]


# =============================================================================
# Чистые гейты меток (тестируются без камеры и Qt)
# =============================================================================
def _median_feats(win: list[tuple]) -> tuple | None:
    """Медиана признаков по окну (устойчивее одного кадра)."""
    if len(win) < 5:
        return None
    cols = list(zip(*win))
    return tuple(float(np.median(c)) for c in cols)


def _ear_ok(win: list[tuple]) -> bool:
    return bool(win) and float(np.median([f[2] for f in win])) >= EAR_MIN


def _head_stable(win: list[tuple]) -> bool:
    """Голова не двигалась внутри окна (nh, nv, yaw, pitch)."""
    if len(win) < 5:
        return False
    nh = [f[3] for f in win]
    nv = [f[4] for f in win]
    yaw = [f[5] for f in win]
    pitch = [f[6] for f in win]
    return (max(nh) - min(nh) + max(nv) - min(nv) <= HEAD_POS_DELTA
            and max(yaw) - min(yaw) + max(pitch) - min(pitch) <= HEAD_ANG_DELTA)


def make_feat9(med: tuple) -> tuple:
    """Признаки модели: (h, v, nh, nv, yaw, pitch, tx, ty, tz) — без ear."""
    return med[:2] + med[3:]


def _cursor_span(hist: list[tuple], t0_ms: float, t1_ms: float) -> float:
    """Разброс курсора по окну (px)."""
    pts = [(x, y) for (t, x, y) in hist if t0_ms <= t <= t1_ms]
    if len(pts) < 2:
        return 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


class IncubatorData:
    """Сэмплы инкубатора (+ кропы на диске). Один живой файл на всё."""

    def __init__(self) -> None:
        self.samples: list[dict] = []
        self.dirty = 0
        self._load()

    def _load(self) -> None:
        if DS_PATH.exists():
            try:
                d = json.loads(DS_PATH.read_text(encoding="utf-8"))
                self.samples = list(d.get("samples", []))
            except Exception:  # noqa: BLE001
                self.samples = []

    def add(self, px: float, py: float, feat9, ear: float, src: str,
            crop=None) -> None:
        s = {
            "px": round(float(px), 1),
            "py": round(float(py), 1),
            "f": [round(float(x), 6) for x in feat9],
            "ear": round(float(ear), 4),
            "src": src,
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        if crop is not None:
            try:
                CROPS_DIR.mkdir(parents=True, exist_ok=True)
                p = CROPS_DIR / f"crop_{len(self.samples):06d}.png"
                cv2.imwrite(str(p), crop)
                s["crop"] = p.name
            except Exception:  # noqa: BLE001
                pass
        self.samples.append(s)
        self.dirty += 1
        if self.dirty >= 10:
            self.save()

    def save(self) -> None:
        DS_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "n": len(self.samples), "samples": self.samples}
        DS_PATH.write_text(json.dumps(data, ensure_ascii=False),
                           encoding="utf-8")
        self.dirty = 0

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        xs = [s["f"] for s in self.samples]
        ys = [[s["px"], s["py"]] for s in self.samples]
        if not xs:
            return np.zeros((0, 9)), np.zeros((0, 2))
        return (np.asarray(xs, dtype=np.float64),
                np.asarray(ys, dtype=np.float64))


# Qt-часть (импорты здесь: выше — чисто вычислительный код без Qt)
from PyQt6.QtCore import QObject, Qt, QTimer
from PyQt6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap, QCursor
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon, QWidget

from app import GazeWorker
from gaze.dataset import GazeDataset
from gaze.personal import PersonalGazeModel


# =============================================================================
# Оверлей: точка-зонд и микро-разминка поверх экрана
# =============================================================================
class _Overlay(QWidget):
    """Прозрачный always-on-top слой без захвата мыши: клики проходят
    сквозь него в обычные окна. Рисует текущую точку, если она есть."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint
                            | Qt.WindowType.WindowStaysOnTopHint
                            | Qt.WindowType.WindowTransparentForInput
                            | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._dot: tuple[float, float] | None = None
        self._color = QColor(DOT_COLORS[0])

    def set_dot(self, pos: tuple[float, float] | None,
                color: str = DOT_COLORS[0]) -> None:
        self._dot = pos
        self._color = QColor(color)
        self.update()

    def paintEvent(self, _ev) -> None:
        if self._dot is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        x, y = int(self._dot[0]), int(self._dot[1])
        glow = QColor(self._color)
        glow.setAlpha(70)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(glow)
        p.drawEllipse(x - 30, y - 30, 60, 60)
        p.setBrush(self._color)
        p.drawEllipse(x - 11, y - 11, 22, 22)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(x - 4, y - 4, 8, 8)


def _eye_pixmap() -> QPixmap:
    """Иконка-глаз для трея (без ассетов)."""
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor("#dfe3ea"), 4))
    p.setBrush(QColor("#141821"))
    p.drawEllipse(4, 14, 56, 36)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#40c4ff"))
    p.drawEllipse(22, 22, 20, 20)
    p.setBrush(QColor("#101018"))
    p.drawEllipse(28, 28, 8, 8)
    p.end()
    return pm


class Incubator(QObject):
    """Контроллер: камера → признаки → метки (клик/зонд/разминка) → модель."""

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        cfg.engine = "self"
        cfg.crops = True                 # кропы глаз — сырьё на будущее

        self.buf = FeatureBuffer()
        self.data = IncubatorData()
        self.cursor_hist: deque[tuple[float, float, float]] = deque(maxlen=600)
        self.last_click: tuple[float, float, float] | None = None
        self._mouse_prev = False
        self.paused = False
        self.n_new = 0                   # сэмплов с последнего дообучения
        self._fitting = False
        self.model = None                # PersonalGazeModel | None
        self.worker: GazeWorker | None = None

        # Зонд
        self.probe: dict | None = None   # {"x","y","t0","color"}
        self._next_probe = time.perf_counter() + PROBE_EVERY_S / 2
        # Микро-разминка
        self.dose: dict | None = None    # {"cx","cy","ax","ay","t0","color"}
        self._next_dose = time.perf_counter() + DOSE_EVERY_S / 2
        self._last_sample_ms = 0.0

        self.overlay = _Overlay()
        scr = QApplication.primaryScreen().geometry()
        self.overlay.setGeometry(scr)
        self.overlay.show()

        self._make_tray()
        self._start_worker()
        self._kick_train(min_samples=500)     # прогрев старыми датасетами

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(POLL_MS)

    # ------------------------------------------------------------ камера ---
    def _start_worker(self) -> None:
        if self.worker is not None:
            return
        self.worker = GazeWorker(self.cfg)
        self.worker.features_ready.connect(self._on_features)
        self.worker.crops_ready.connect(self._on_crop)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _stop_worker(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(2000)
            self.worker = None

    def _on_features(self, h, v, ear, nh, nv, yaw, pitch, tx, ty, tz) -> None:
        self.buf.add(time.perf_counter() * 1000.0,
                     (h, v, ear, nh, nv, yaw, pitch, tx, ty, tz))

    def _on_crop(self, crop) -> None:
        self.buf.crop = crop

    def _on_failed(self, msg: str) -> None:
        self._toast("Инкубатор: камера", msg.replace("\n", " ")[:160])

    # ------------------------------------------------------------- приём ---
    def _accept(self, x: float, y: float, med: tuple, src: str) -> None:
        feat9 = make_feat9(med)
        self.data.add(x, y, feat9, med[2], src,
                      crop=self.buf.crop if self.cfg.crops else None)
        self._last_sample_ms = time.perf_counter() * 1000.0
        self.n_new += 1
        self._update_tray()
        if self.n_new >= REFIT_EVERY and not self._fitting:
            self._kick_train()

    def _on_click(self, now_ms: float, x: float, y: float) -> None:
        t0 = now_ms - CLICK_BACK_MS[1]
        t1 = now_ms - CLICK_BACK_MS[0]
        win = self.buf.window(t0, t1)
        if len(win) < 5 or not _ear_ok(win) or not _head_stable(win):
            return
        if _cursor_span(list(self.cursor_hist), now_ms - 800, now_ms) \
                < CLICK_MIN_CURS_MOVE:
            return
        if self.last_click is not None:
            lt, lx, ly = self.last_click
            if (now_ms - lt < MIN_LABEL_GAP_S * 1000.0
                    or math.hypot(x - lx, y - ly) < MIN_LABEL_DIST):
                return
        med = _median_feats(win)
        if med is None:
            return
        self._accept(x, y, med, "click")
        self.last_click = (now_ms, x, y)

    # -------------------------------------------------------------- тик ---
    def tick(self) -> None:
        now = time.perf_counter()
        now_ms = now * 1000.0
        pos = QCursor.pos()
        self.cursor_hist.append((now_ms, float(pos.x()), float(pos.y())))
        down = _mouse_down()
        if down and not self._mouse_prev and not self.paused \
                and self.worker is not None:
            self._on_click(now_ms, float(pos.x()), float(pos.y()))
        self._mouse_prev = down

        idle = _idle_seconds()
        # Камера спит при долгом простое (LED гаснет), просыпается сама
        if idle >= IDLE_STOP_S:
            self._stop_worker()
        elif idle < IDLE_STOP_S and self.worker is None and not self.paused:
            self._start_worker()

        if self.paused or self.worker is None:
            if self.probe is not None:
                self._end_probe()
            if self.dose is not None:
                self._end_dose()
            return

        if self.dose is not None:
            self._tick_dose(now)
            return                       # во время разминки зондов не даём
        if self.probe is not None:
            self._tick_probe(now)
            return
        if now >= self._next_probe and idle >= PROBE_AFTER_IDLE_S:
            self._start_probe()
        elif (now >= self._next_dose and idle >= DOSE_AFTER_IDLE_S
              and now_ms - self._last_sample_ms
              > DOSE_STALE_SAMPLES_S * 1000.0):
            self._start_dose()

    # -------------------------------------------------------------- зонд ---
    def _start_probe(self) -> None:
        scr = QApplication.primaryScreen().geometry()
        x = scr.x() + 80 + random.random() * max(1, scr.width() - 160)
        y = scr.y() + 80 + random.random() * max(1, scr.height() - 160)
        color = DOT_COLORS[len(self.data.samples) % len(DOT_COLORS)]
        self.probe = {"x": x, "y": y, "t0": time.perf_counter(), "color": color}
        self.overlay.set_dot((x, y), color)

    def _tick_probe(self, now: float) -> None:
        if now - self.probe["t0"] >= PROBE_VISIBLE_S:
            self._end_probe()

    def _end_probe(self) -> None:
        pr, self.probe = self.probe, None
        self.overlay.set_dot(None)
        self._next_probe = time.perf_counter() + PROBE_EVERY_S
        if pr is None:
            return
        t0_ms = pr["t0"] * 1000.0
        w0, w1 = t0_ms + PROBE_WINDOW_MS[0], t0_ms + PROBE_WINDOW_MS[1]
        win = self.buf.window(w0, w1)
        med = _median_feats(win)
        if (med is None or not _ear_ok(win) or not _head_stable(win)
                or _cursor_span(list(self.cursor_hist), w0, w1)
                > PROBE_CURSOR_MOVE_MAX):
            return                       # не досмотрел / занят — метки нет
        self._accept(pr["x"], pr["y"], med, "probe")

    # -------------------------------------------------------- разминка ---
    def _start_dose(self) -> None:
        scr = QApplication.primaryScreen().geometry()
        cx = scr.x() + scr.width() * (0.30 + 0.40 * random.random())
        cy = scr.y() + scr.height() * (0.32 + 0.36 * random.random())
        color = DOT_COLORS[len(self.data.samples) % len(DOT_COLORS)]
        self.dose = {"cx": cx, "cy": cy,
                     "ax": scr.width() * 0.15, "ay": scr.height() * 0.10,
                     "t0": time.perf_counter(), "color": color,
                     "last_sample_ms": 0.0}

    def _tick_dose(self, now: float) -> None:
        d = self.dose
        el = now - d["t0"]
        if el >= DOSE_S:
            self._end_dose()
            return
        u = el / DOSE_S
        x = d["cx"] + d["ax"] * math.sin(2 * math.pi * u + math.pi / 2)
        y = d["cy"] + d["ay"] * math.sin(2 * math.pi * 2 * u)
        self.overlay.set_dot((x, y), d["color"])
        now_ms = now * 1000.0
        if el > 0.5 and now_ms - d["last_sample_ms"] > 60.0:
            win = self.buf.window(now_ms - 300, now_ms)
            med = _median_feats(win)
            if med is not None and _ear_ok(win) and _head_stable(win):
                self._accept(x, y, med, "pursuit")
                d["last_sample_ms"] = now_ms

    def _end_dose(self) -> None:
        self.dose = None
        self.overlay.set_dot(None)
        self._next_dose = time.perf_counter() + DOSE_EVERY_S

    def _dose_now(self) -> None:
        if self.dose is None and not self.paused and self.worker is not None:
            self._start_dose()

    # ------------------------------------------------------------ модель ---
    def _kick_train(self, min_samples: int = 300) -> None:
        if self._fitting:
            return
        X, Y = self._all_training_data()
        if len(X) < min_samples:
            return
        self._fitting = True
        threading.Thread(target=self._train_worker, args=(X, Y),
                         daemon=True).start()

    def _all_training_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Сэмплы инкубатора + старые датасеты collector.py."""
        Xs: list[np.ndarray] = []
        Ys: list[np.ndarray] = []
        X, Y = self.data.to_arrays()
        if len(X):
            Xs.append(X)
            Ys.append(Y)
        try:
            old = sorted((ROOT / "datasets").glob("dataset_*.json"))
            if old:
                X2, Y2 = GazeDataset.merge(old).to_arrays()
                if len(X2):
                    Xs.append(X2)
                    Ys.append(Y2)
        except Exception:  # noqa: BLE001
            pass
        if not Xs:
            return np.zeros((0, 9)), np.zeros((0, 2))
        return np.vstack(Xs), np.vstack(Ys)

    def _train_worker(self, X, Y) -> None:
        try:
            m = PersonalGazeModel()
            info = m.fit(X, Y)
            self.model = m
            m.save(MODEL_PATH)
            self._toast("Модель обновлена",
                        f"{info['kind']}, ошибка {info['val_err_px']:.0f} px")
        except Exception as e:  # noqa: BLE001
            self._toast("Ошибка обучения", str(e)[:140])
        finally:
            self._fitting = False
            self.n_new = 0

    # -------------------------------------------------------------- трей ---
    def _make_tray(self) -> None:
        self.tray = None
        self._act_pause = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            print("(трей недоступен — без иконки; статус печатается в консоль)")
            return
        menu = QMenu()
        self._act_pause = QAction("Пауза", menu)
        self._act_pause.triggered.connect(self._toggle_pause)
        act_dose = QAction("Разминка сейчас", menu)
        act_dose.triggered.connect(self._dose_now)
        act_stat = QAction("Статистика", menu)
        act_stat.triggered.connect(self._show_stats)
        act_quit = QAction("Выход", menu)
        act_quit.triggered.connect(self.quit)
        for a in (self._act_pause, act_dose, act_stat, act_quit):
            menu.addAction(a)
        self.tray = QSystemTrayIcon(QIcon(_eye_pixmap()))
        self.tray.setContextMenu(menu)
        self.tray.show()
        self._update_tray()

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        if self._act_pause is not None:
            self._act_pause.setText("Продолжить" if self.paused else "Пауза")
        if self.paused:
            self._stop_worker()
        else:
            self._start_worker()
        self._update_tray()

    def _show_stats(self) -> None:
        n = len(self.data.samples)
        today = sum(1 for s in self.data.samples
                    if s.get("created", "").startswith(
                        f"{datetime.now():%Y-%m-%d}"))
        srcs: dict[str, int] = {}
        for s in self.data.samples:
            srcs[s["src"]] = srcs.get(s["src"], 0) + 1
        mm = (f"{self.model.kind}, {self.model.val_err_px:.0f} px"
              if self.model is not None else "не обучена")
        self._toast("Инкубатор", f"сэмплов {n} (сегодня {today}); "
                    f"{srcs}; модель: {mm}")

    def _update_tray(self) -> None:
        if self.tray is not None:
            self.tray.setToolTip(f"Инкубатор: {len(self.data.samples)} сэмплов"
                                 + (" (пауза)" if self.paused else ""))

    def _toast(self, title: str, text: str) -> None:
        if self.tray is not None:
            self.tray.showMessage(
                title, text, QSystemTrayIcon.MessageIcon.Information, 3000)
        else:
            print(f"[{title}] {text}")

    def quit(self) -> None:
        self.data.save()
        self._stop_worker()
        QApplication.quit()


def main() -> int:
    import argparse

    from app import CONFIG_PATH, load_config

    ap = argparse.ArgumentParser(description="Инкубатор сэмплов")
    ap.add_argument("--camera", type=int, default=None,
                    help="индекс камеры (иначе — из config.json)")
    args = ap.parse_args()
    cfg = load_config(CONFIG_PATH)
    if args.camera is not None:
        cfg.camera = args.camera
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)     # живём в трее
    inc = Incubator(cfg)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
