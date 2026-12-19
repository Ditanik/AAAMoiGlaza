#!/usr/bin/env python3
"""Сборщик персонального датасета: плавно движущийся курсор + обучение на лету.

Идея (pursuit calibration, Pfeuffer et al. UIST 2013): пользователь следит
глазами за плавно движущейся точкой. Качество сэмплов обеспечивается так:
  - маршрут 1 — пишутся все стабильные кадры (глаза открыты, голова
    неподвижна); пользователь по инструкции следует за точкой, неожиданности
    на точке удерживают внимание;
  - маршруты 2+ — сэмпл проходит, только если текущая модель предсказывает
    точку рядом с целью (радиус щедрый и сжимается — схема EyeGestures);
    кадры-«выбросы» уходят в дебаг-лог.
Корреляционный гейт из литературы здесь не работает: кривизна Лиссажу на
окне ~0.33 с ниже шума признаков при 640×480 (проверено расчётом), поэтому
он оставлен в gaze/dataset.py для будущего неявного режима.

Правила интерфейса (по фидбеку Данила, 2026-12-01 и 2026-12-03):
  - во время маршрута экран ЧИСТЫЙ: только точка и неожиданности,
    никакого текста (текст отвлекает глаза от преследования);
  - в маршруте спрятано ВСЁ, кроме точки: кнопки и превью камеры;
    Esc — «Готово», пробел — пауза (UI виден на паузе и в отдыхе);
  - точка движется плавно (60 Гц, без пульсации — от пульсации рябит);
  - в паузах между маршрутами показываем прогресс: сколько сэмплов собрано,
    сколько ещё желательно и сколько примерно маршрутов осталось.

Между маршрутами программа предлагает переставить камеру — разнообразие позы
головы делает модель устойчивей. После каждого маршрута фоново дообучается
персональная модель (ridge или маленький MLP на numpy) и рисуется серый диск
— куда, по её мнению, вы смотрите сейчас.

Запуск:
    python collector.py            # камера 0
    python collector.py --camera 1

Файлы:
    datasets/dataset_<дата>.json  — сэмплы, прошедшие гейт корреляции
    datasets/debug_<дата>.json    — ВСЕ стабильные сэмплы (corr=-1, если гейт
                                    не пропустил) — для настройки гейта
    personal_model.json           — персональная модель (её подхватывает app.py)
"""

from __future__ import annotations

import math
import random
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMainWindow, QPushButton, QVBoxLayout, QWidget

from app import GazeWorker
from app_config import Config
from gaze import EMASmoother
from gaze.dataset import GazeDataset
from gaze.personal import PersonalGazeModel

ROOT = Path(__file__).resolve().parent
DATASETS_DIR = ROOT / "datasets"
MODEL_PATH = ROOT / "personal_model.json"

# Параметры маршрута (по литературе: 6–13°/с, 20–40 с, покрытие всего экрана)
ROUTE_S = 40.0          # длительность одного маршрута
REPROMPT_S = 12.0       # пауза «переставьте камеру»
DROP_START_S = 0.5      # начало маршрута не пишем (лаг преследования 80–130 мс)
TICK_MS = 16            # 60 Гц — плавное движение точки (при 30 Гц рябит)
MAX_ROUTES = 8          # предел; обычно хватает раньше
DESIRED_SAMPLES = 3000  # цель сбора (для подсказки «сколько ещё»)
# Гейт по ошибке модели (маршруты 2+): радиус от 350 px, сжимается до 150
GATE_PX0 = 350.0
GATE_PX_MIN = 150.0

# Гейты стабильности (как в app.py: моргание и движение головы)
EAR_MIN = 0.16
HEAD_POS_DELTA = 0.010
HEAD_ANG_DELTA = 0.05

# Цвета микрозадачи: точка меняет цвет — внимание держится на цели
TARGET_COLORS = ("#ff5252", "#40c4ff", "#69f0ae", "#ffab40", "#e040fb")


class CollectorWindow(QMainWindow):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle("АААМоиГлаза — сбор датасета")
        self.state = "route"            # route | reposition | done
        self.route_no = 0               # завершённых маршрутов (всего, с тёплым стартом)
        self.route_no_start = 0         # маршрутов на момент запуска сессии
        self.route_t0 = time.perf_counter()
        self.reprompt_t0 = 0.0
        self.target: tuple[float, float] | None = None
        self.target_color = TARGET_COLORS[0]
        self._last_raw = None           # ссылка на последний кортеж признаков
        self._face_gone: float | None = None   # с какого времени лица нет
        self._ever_features = False     # камера уже отдавала признаки
        self._prev_now = time.perf_counter()
        # Неожиданности (удержание внимания)
        self._next_surprise = time.perf_counter() + random.uniform(3.0, 7.0)
        self._effect = ("none", 0.0)    # (вид, время окончания)

        self.smoother = EMASmoother(alpha=cfg.alpha)
        self.raw: tuple[float, ...] | None = None
        self.smooth: tuple[float, ...] | None = None
        self._hist: list[tuple[float, ...]] = []
        self._route_samples = 0         # сэмплов за текущий маршрут

        self.ds = GazeDataset((0, 0), cfg.camera)        # screen уточним при старте
        self.model: PersonalGazeModel | None = None
        self.model_msg = ""
        self._fitting = False
        self._train_warmup()                             # старые датасеты + модель

        # --- UI ---
        central = QWidget()
        self.setCentralWidget(central)
        vbox = QVBoxLayout(central)
        vbox.setContentsMargins(0, 0, 0, 0)
        vbox.setSpacing(0)
        self.canvas = _Canvas(self)
        vbox.addWidget(self.canvas, 1)
        btns = QHBoxLayout()
        btns.setContentsMargins(12, 8, 12, 10)
        btns.setSpacing(10)
        self.b_pause = QPushButton("Пауза")
        self.b_dot = QPushButton("Диск: вкл")
        self.b_done = QPushButton("Готово")
        self.b_stop = QPushButton("Стоп")
        for b in (self.b_pause, self.b_dot, self.b_done, self.b_stop):
            b.setMinimumHeight(44)
            b.setFont(QFont("Segoe UI", 13))
            btns.addWidget(b)
        self.b_pause.clicked.connect(self._toggle_pause)
        self.b_dot.clicked.connect(self._toggle_dot)
        self.b_done.clicked.connect(self.finish)
        self.b_stop.clicked.connect(self._stop)
        # Кнопки — в один виджет-обёртку: в маршруте прячем его целиком
        self.btn_wrap = QWidget()
        self.btn_wrap.setLayout(btns)
        vbox.addWidget(self.btn_wrap)

        # Маленькое превью камеры в углу — видеть, что лицо найдено
        self.preview = QLabel(self.canvas)
        self.preview.setFixedSize(200, 133)
        self.preview.setStyleSheet(
            "background:#000; border:1px solid #3a3a4a; border-radius:4px;"
        )
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setText("камера")
        self.preview.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self.paused = False
        self.show_dot = True
        self._dwell_btn: QPushButton | None = None
        self._dwell_t0 = 0.0

        # --- Камера ---
        self.worker = GazeWorker(cfg)
        self.worker.features_ready.connect(self.on_features)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.face_lost.connect(self.on_face_lost)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(TICK_MS)

        self.showFullScreen()
        self._sync_preview()
        self._start_route()          # первый маршрут стартует сразу

    # ------------------------------------------------------------ камера ---
    def on_features(self, h: float, v: float, ear: float, nh: float, nv: float,
                    yaw: float = 0.0, pitch: float = 0.0,
                    tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> None:
        self._ever_features = True
        self.raw = (h, v, ear, nh, nv, yaw, pitch, tx, ty, tz)
        self._hist.append(self.raw)
        if len(self._hist) > 8:
            self._hist.pop(0)

    def on_face_lost(self) -> None:
        self.raw = None
        if self._face_gone is None:
            self._face_gone = time.perf_counter()

    def on_frame(self, frame) -> None:
        try:
            import cv2

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hh, ww, ch = rgb.shape
            qimg = QImage(rgb.data, ww, hh, ch * ww, QImage.Format.Format_RGB888).copy()
            self.preview.setPixmap(
                QPixmap.fromImage(qimg).scaled(
                    self.preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        except Exception:  # noqa: BLE001
            pass

    def _on_failed(self, msg: str) -> None:
        self.canvas.set_error(msg)

    def _sync_preview(self) -> None:
        self.preview.move(self.canvas.width() - self.preview.width() - 12, 12)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._sync_preview()

    def keyPressEvent(self, ev) -> None:
        k = ev.key()
        if k == Qt.Key.Key_Escape:
            self.finish()             # в маршруте UI скрыт — выход без мыши
        elif k == Qt.Key.Key_Space:
            self._toggle_pause()
        else:
            super().keyPressEvent(ev)

    def _sample_ok(self) -> bool:
        r = self.raw
        if r is None or r[2] < EAR_MIN:
            return False
        if len(self._hist) >= 6:
            old = self._hist[0]
            if (abs(r[3] - old[3]) + abs(r[4] - old[4]) > HEAD_POS_DELTA
                    or abs(r[5] - old[5]) + abs(r[6] - old[6]) > HEAD_ANG_DELTA):
                return False
        return True

    # ------------------------------------------------------------ траектория
    def _target_at(self, t: float) -> tuple[float, float]:
        """Лиссажус 2:3 по экрану, u∈[0,1] за ROUTE_S (горизонталь доминирует)."""
        w, h = self.width() or 1536, self.height() or 864
        mx, my = 0.12 * w, 0.12 * h
        cx, cy = w / 2, h / 2
        ax, ay = (w / 2 - mx), (h / 2 - my)
        u = t / ROUTE_S
        x = cx + ax * math.sin(2 * math.pi * 2 * u + math.pi / 2)
        y = cy + ay * math.sin(2 * math.pi * 3 * u)
        return x, y

    # ------------------------------------------------- неожиданности -------
    def _maybe_surprise(self, now: float, tx: float, ty: float) -> None:
        if now < self._next_surprise:
            return
        kind = random.choice(("burst", "star", "grow", "rainbow"))
        dur = {"burst": 0.8, "star": 1.2, "grow": 0.7, "rainbow": 0.9}[kind]
        self._effect = (kind, now + dur)
        if kind == "burst":
            self.canvas.spawn_burst(tx, ty, QColor(self.target_color))
        self._next_surprise = now + random.uniform(3.0, 7.0)

    # ---------------------------------------------------------------- tick
    def tick(self) -> None:
        now = time.perf_counter()
        dt = min(0.2, max(0.0, now - self._prev_now))
        self._prev_now = now
        self.smoothing_update()
        hold = False                    # маршрут на паузе (лица нет)
        if self.state == "route":
            # Лицо пропало (ушёл / вебка отвалилась) — маршрут ЗАМИРАЕТ:
            # таймер маршрута стоит, точка заморожена, сэмплы не сгорают.
            if self.raw is None:
                if self._face_gone is None:
                    self._face_gone = now
                if now - self._face_gone > 1.0:
                    self.route_t0 += dt
                    hold = True
            else:
                self._face_gone = None
            route_t = now - self.route_t0
            tx, ty = self._target_at(route_t)
            self.target = (tx, ty)
            # микрозадача: цвет цели меняется каждые ~1.2 с
            k = int(route_t / 1.2) % len(TARGET_COLORS)
            self.target_color = TARGET_COLORS[k]
            self._maybe_surprise(now, tx, ty)

            # Сэмпл — только на НОВОМ кадре камеры (не дубли) и на стабильном
            # кадре (глаза открыты, голова неподвижна). Гейт качества:
            #   маршрут 1 (модели нет) — пишем всё стабильное: пользователь
            #     по инструкции следует за точкой, surprises держат внимание;
            #   маршруты 2+ — сэмпл проходит, если модель предсказала точку
            #     рядом с целью (радиус щедрый и сжимается; схема EyeGestures).
            if route_t > DROP_START_S and self.raw is not None and self.raw is not self._last_raw:
                self._last_raw = self.raw
                if self._sample_ok() and self.smooth is not None:
                    # feat = (h, v, nh, nv, yaw, pitch, tx, ty, tz) — 9 признаков
                    feat = self.smooth[:2] + self.smooth[3:]
                    pred = None
                    if self.model is not None and not self._fitting:
                        try:
                            pred = self.model.predict(feat)
                        except Exception:  # noqa: BLE001
                            pred = None
                    if pred is None:
                        gated, corr = True, -1.0          # без модели: всё стабильное
                    else:
                        err = math.hypot(pred[0] - tx, pred[1] - ty)
                        gate = max(GATE_PX_MIN, GATE_PX0 - 0.05 * self.ds.n_samples)
                        gated, corr = err <= gate, round(err, 1)
                    self.ds.add_sample(route_t, tx, ty, feat, self.raw[2], corr,
                                       gated=gated)
                    if gated:
                        self._route_samples += 1
            if route_t >= ROUTE_S:
                self._end_route()
        elif self.state == "reposition":
            # Отсчёт паузы тоже ждёт возвращения лица (можно отойти)
            if self.raw is None and self._face_gone is not None \
                    and now - self._face_gone > 1.0:
                self.reprompt_t0 += dt
                hold = True
            left = REPROMPT_S - (now - self.reprompt_t0)
            self.target = None
            if left <= 0:
                self._start_route()

        self.canvas.tick(TICK_MS)
        # В маршруте экран ЧИСТЫЙ: кроме точки скрыты и кнопки, и превью
        # (по фидбеку Данила, 2026-12-03); возвращаются в паузе/отдыхе
        ui_visible = self.paused or self.state != "route"
        self.btn_wrap.setVisible(ui_visible)
        self.preview.setVisible(ui_visible)
        # Немая подсказка вместо чёрного экрана: если камеры нет — что делать
        hint = ""
        if self.state == "route" and self.raw is None \
                and self._face_gone is not None and now - self._face_gone > 3.0:
            hint = ("Камера открывается, секунду..."
                    if not self._ever_features else
                    "Лица нет в кадре: сядь напротив камеры или проверь шторку")
        self.canvas.set_state(self.state, self.route_no, self.target,
                              self.target_color, self.status_text(),
                              self._effect, hold, hint)
        self.canvas.set_dot(self._prediction())
        self._dwell_buttons(now)

    def smoothing_update(self) -> None:
        self.smooth = self.smoother.update(*self.raw) if self.raw is not None else None

    def _prediction(self) -> tuple[float, float] | None:
        if not self.show_dot or self.smooth is None or self.model is None:
            return None
        try:
            feat = self.smooth[:2] + self.smooth[3:]
            return self.model.predict(feat)
        except Exception:  # noqa: BLE001
            return None

    def status_text(self) -> str:
        """Текст ТОЛЬКО для пауз: в маршруте экран чистый."""
        if self.state == "route":
            return ""
        n = self.ds.n_samples
        left = max(0, int(REPROMPT_S - (time.perf_counter() - self.reprompt_t0)))
        per_route = max(self._route_samples, 300)  # типичная урожайность маршрута
        routes_left = max(0, math.ceil((DESIRED_SAMPLES - n) / per_route)) if n < DESIRED_SAMPLES else 0
        if routes_left == 0 and n >= DESIRED_SAMPLES:
            tail = "Цель достигнута — можно заканчивать («Готово»)."
        else:
            tail = f"ещё желательно ≈{max(0, DESIRED_SAMPLES - n)} сэмплов ≈ {routes_left} маршрута(ов)"
        warn = ""
        if self._route_samples == 0 and self.route_no > self.route_no_start:
            warn = "  ⚠ за прошлый маршрут не собрано ничего: смотрите ТОЧНО за точкой (проверьте превью — видно ли лицо)"
        err = f"{self.model.val_err_px:.0f} px" if self.model else "—"
        fit = f" | модель: {self.model.kind}, ошибка {err}" if self.model else ""
        return (f"Собрано {n} из желательно ~{DESIRED_SAMPLES} ({tail}).{fit}{warn}\n"
                f"Отдых: переставьте камеру или измените позу — новый маршрут через {left} с.")

    # ------------------------------------------------------------- маршруты
    def _start_route(self) -> None:
        self.state = "route"
        self.route_t0 = time.perf_counter()
        self._route_samples = 0
        self._last_raw = None
        self.smoother.reset()
        self.ds.start_route(self.route_no + 1)
        if self.width() > 0:
            self.ds.screen = [self.width(), self.height()]

    def _end_route(self) -> None:
        self.ds.end_route(time.perf_counter() - self.route_t0)
        self.route_no += 1
        self._kick_train()
        if self.ds.n_samples >= DESIRED_SAMPLES:
            self.finish()
            return
        if self.route_no - self.route_no_start >= MAX_ROUTES:
            self.finish()
            return
        self.state = "reposition"
        self.reprompt_t0 = time.perf_counter()

    # ------------------------------------------------------------- обучение
    def _train_warmup(self) -> None:
        """Подхватить старые датасеты и прежнюю модель, если есть."""
        try:
            old = sorted(DATASETS_DIR.glob("dataset_*.json"))
            if old:
                base = GazeDataset.merge(old)
                self.ds.routes = base.routes
                self.ds.screen = base.screen
                self.route_no = len(base.routes)
        except Exception:  # noqa: BLE001
            pass
        if MODEL_PATH.exists():
            try:
                self.model = PersonalGazeModel.load(MODEL_PATH)
                self.model_msg = f"загружена прежняя ({self.model.kind})"
            except Exception:  # noqa: BLE001
                self.model = None
        self.route_no_start = self.route_no
        self._kick_train(min_samples=500)

    def _kick_train(self, min_samples: int = 300) -> None:
        X, Y = self.ds.to_arrays()
        if len(X) < min_samples or self._fitting:
            return
        self._fitting = True
        threading.Thread(target=self._train_worker, args=(X, Y), daemon=True).start()

    def _train_worker(self, X, Y) -> None:
        try:
            m = PersonalGazeModel()
            info = m.fit(X, Y)
            self.model = m
            self.model_msg = (f"{info['kind']}, ошибка проверки {info['val_err_px']:.0f} px, "
                              f"сэмплов {info['n_train']}+{info['n_val']}")
            try:
                m.save(MODEL_PATH)
            except Exception:  # noqa: BLE001
                pass
        except Exception as e:  # noqa: BLE001
            self.model_msg = f"ошибка обучения: {e}"
        finally:
            self._fitting = False

    # ------------------------------------------------------------- финал
    def finish(self) -> None:
        self.state = "done"
        self.timer.stop()
        # дождаться текущего обучения
        while self._fitting:
            time.sleep(0.05)
        self._kick_train(min_samples=30)
        while self._fitting:
            time.sleep(0.05)
        if self.ds.n_samples or self.ds.routes:
            try:
                p = self.ds.save(DATASETS_DIR / f"dataset_{datetime.now():%Y%m%d_%H%M}.json")
                msg = f"Датасет сохранён: {p.name} ({self.ds.n_samples} сэмплов).\n"
            except Exception as e:  # noqa: BLE001
                msg = f"Датасет НЕ сохранён: {e}\n"
        else:
            msg = "Сэмплов не собрано — датасет не пишем.\n"
        try:
            pd = self.ds.save_debug(DATASETS_DIR / f"debug_{datetime.now():%Y%m%d_%H%M}.json")
            msg += f"Дебаг-лог (все кадры): {pd.name}\n"
        except Exception:  # noqa: BLE001
            pass
        if self.model is not None:
            try:
                mp = self.model.save(MODEL_PATH)
                msg += f"Модель сохранена: {mp.name} ({self.model.kind}, {self.model_msg})"
            except Exception as e:  # noqa: BLE001
                msg += f"Модель НЕ сохранена: {e}"
        else:
            msg += "Модель не обучена (мало данных)."
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(2000)
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.information(self, "Сбор завершён", msg)
        self.close()

    def _stop(self) -> None:
        # «Стоп» — то же, что «Готово»: данные ценны и без идеала
        self.finish()

    # ------------------------------------------------------------- прочее
    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.b_pause.setText("Продолжить" if self.paused else "Пауза")

    def _toggle_dot(self) -> None:
        self.show_dot = not self.show_dot
        self.b_dot.setText("Диск: вкл" if self.show_dot else "Диск: выкл")

    def _dwell_buttons(self, now: float) -> None:
        """Dwell-нажатие кнопок предсказанной точкой (если модель есть)."""
        pos = self._prediction()
        if pos is None or self.paused:
            self._dwell_btn = None
            return
        gpos = self.canvas.mapToGlobal(QPoint(int(pos[0]), int(pos[1])))
        btn = None
        for b in (self.b_pause, self.b_dot, self.b_done, self.b_stop):
            if b.isVisible() and b.geometry().contains(b.mapFromGlobal(gpos)):
                btn = b
                break
        if btn is None or btn is not self._dwell_btn:
            self._dwell_btn = btn
            self._dwell_t0 = now
            return
        if now - self._dwell_t0 >= 0.8:
            self._dwell_btn = None
            btn.click()

    def closeEvent(self, ev) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(2000)
        super().closeEvent(ev)


# =============================================================================
# Неожиданности: искры «салюта»
# =============================================================================
class _Spark:
    __slots__ = ("x", "y", "vx", "vy", "life", "color")

    def __init__(self, x: float, y: float, color: QColor) -> None:
        ang = random.uniform(0, 2 * math.pi)
        spd = random.uniform(120, 320)
        self.x, self.y = x, y
        self.vx, self.vy = math.cos(ang) * spd, math.sin(ang) * spd
        self.life = random.uniform(0.45, 0.8)
        self.color = QColor(color)


class _Canvas(QWidget):
    """Полотно: во время маршрута ТОЛЬКО точка (+неожиданности), без текста."""

    def __init__(self, owner: CollectorWindow) -> None:
        super().__init__()
        self.owner = owner
        self._state = "route"
        self._route_no = 0
        self._target: tuple[float, float] | None = None
        self._color = TARGET_COLORS[0]
        self._text = ""
        self._dot: tuple[float, float] | None = None
        self._phase = 0.0
        self._error = ""
        self._sparks: list[_Spark] = []
        self._effect = ("none", 0.0)
        self._hold = False              # маршрут на паузе (лица нет)
        self._hint = ""                 # тусклая подсказка при проблеме

    def set_state(self, state, route_no, target, color, text, effect,
                  hold: bool = False, hint: str = "") -> None:
        self._state, self._route_no = state, route_no
        self._target, self._color, self._text = target, color, text
        self._effect = effect
        self._hold = hold
        self._hint = hint
        self.update()

    def set_dot(self, pos) -> None:
        self._dot = pos
        self.update()

    def set_error(self, msg: str) -> None:
        self._error = msg
        self.update()

    def spawn_burst(self, x: float, y: float, color: QColor) -> None:
        self._sparks.extend(_Spark(x, y, color) for _ in range(10))

    def tick(self, dt_ms: int) -> None:
        dt = dt_ms / 1000.0
        alive: list[_Spark] = []
        for s in self._sparks:
            s.life -= dt
            if s.life <= 0:
                continue
            s.x += s.vx * dt
            s.y += s.vy * dt
            s.vy += 160 * dt           # лёгкая «гравитация»
            s.vx *= 0.985
            alive.append(s)
        self._sparks = alive
        if self._sparks:
            self.update()

    # ---------------------------------------------------------------- paint
    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#0b0b10"))

        if self._error:
            p.setPen(QColor("#ff8a80"))
            f = QFont("Segoe UI", 16)
            p.setFont(f)
            p.drawText(self.rect().adjusted(30, 30, -30, -30),
                       Qt.AlignmentFlag.AlignCenter, f"ОШИБКА:\n{self._error}")
            return

        # --- Текст только в паузах (в маршруте экран чистый) ---
        if self._state == "reposition" and self._text:
            p.setPen(QColor("#e8e8f0"))
            f = QFont("Segoe UI", 19)
            f.setBold(True)
            p.setFont(f)
            p.drawText(self.rect().adjusted(40, 40, -40, -160),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                       "Отдых — переставьте камеру")
            p.setPen(QColor("#9a9aa8"))
            p.setFont(QFont("Segoe UI", 14))
            p.drawText(self.rect().adjusted(40, 90, -40, -120),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                       self._text)

        now = time.perf_counter()
        effect_on = now < self._effect[1]
        kind = self._effect[0] if effect_on else "none"

        # --- Искры ---
        for s in self._sparks:
            c = QColor(s.color)
            c.setAlpha(max(0, int(255 * min(1.0, s.life / 0.5))))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c)
            p.drawEllipse(QPoint(int(s.x), int(s.y)), 5, 5)

        # --- Цель ---
        if self._target is not None:
            x, y = self._target
            color = QColor(self._color)
            if self._hold:
                color.setAlpha(70)      # на паузе (лица нет) — тускло
            if kind == "rainbow" and not self._hold:
                color = QColor.fromHsv(int((now * 500) % 360), 210, 255)
            radius = 16
            if kind == "grow":
                radius = 26
            # мягкое свечение без пульсации (пульсация вызывает рябь)
            glow = QColor(color)
            glow.setAlpha(46)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(glow)
            p.drawEllipse(int(x) - radius - 16, int(y) - radius - 16,
                          2 * (radius + 16), 2 * (radius + 16))
            p.setBrush(color)
            if kind == "star":
                self._draw_star(p, x, y, radius + 8, color)
            else:
                p.drawEllipse(int(x) - radius, int(y) - radius, 2 * radius, 2 * radius)
            p.setBrush(QColor("#ffffff"))
            p.drawEllipse(int(x) - 5, int(y) - 5, 10, 10)

        # --- Серый диск-предсказание ---
        if self._dot is not None:
            x, y = self._dot
            p.setPen(QPen(QColor(200, 200, 210, 220), 3))
            p.setBrush(QColor(160, 160, 170, 40))
            p.drawEllipse(int(x) - 14, int(y) - 14, 28, 28)
            p.drawPoint(int(x), int(y))

        # --- Тусклая подсказка (камера открывается / лица нет) ---
        if self._hint and not self._error:
            p.setPen(QColor(232, 232, 240, 150))
            p.setFont(QFont("Segoe UI", 15))
            p.drawText(self.rect().adjusted(40, 40, -40, -40),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
                       self._hint)

    def _draw_star(self, p: QPainter, x: float, y: float, r: float, color: QColor) -> None:
        path = QPainterPath()
        pts = []
        for i in range(10):
            ang = math.pi / 2 + i * math.pi / 5
            rr = r if i % 2 == 0 else r * 0.45
            pts.append((x + rr * math.cos(ang), y - rr * math.sin(ang)))
        path.moveTo(pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            path.lineTo(px, py)
        path.closeSubpath()
        p.fillPath(path, color)


def main() -> int:
    import argparse

    from app import CONFIG_PATH, load_config

    ap = argparse.ArgumentParser(description="Сборщик персонального датасета")
    ap.add_argument("--camera", type=int, default=None,
                    help="индекс камеры (иначе — из config.json)")
    args = ap.parse_args()

    cfg = load_config(CONFIG_PATH)
    cfg.engine = "self"  # сборщик всегда на наших признаках
    if args.camera is not None:
        cfg.camera = args.camera   # батник подбирает камеру camera_pick.py
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = CollectorWindow(cfg)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
