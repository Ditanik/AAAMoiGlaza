# OpenVINO ADAS в лаборатории

`gaze_engine_lab.ov.Engine(device="CPU")` использует FP32-модель Intel
`gaze-estimation-adas-0002`. Она возвращает направление взгляда, которое
лаборатория может откалибровать на координаты экрана.

## Установка и локальный кэш

Из каталога `lab` (Windows PowerShell):

```powershell
& ..\labenv\Scripts\python.exe -m pip install --only-binary=:all: openvino==2026.5.1 openvino-telemetry==2026.5.1
& ..\labenv\Scripts\python.exe -m gaze_engine_lab.ov_fetch
& ..\labenv\Scripts\python.exe -m unittest -v gaze_engine_lab.test_ov
```

Проверенное окружение: Python 3.13.17, `numpy==2.5.5`,
`opencv-contrib-python==5.1.0.95`, `openvino==2026.5.1`,
`openvino-telemetry==2026.5.1`; для прогона с детектором — `mediapipe==1.5.0`.
При отсутствии кэша тест реального инференса пропускается.

Загрузчик сверяет размер и SHA-384 XML и BIN с
[манифестом OMZ 2024.6.0](https://github.com/openvinotoolkit/open_model_zoo/blob/2024.6.0/models/intel/gaze-estimation-adas-0002/model.yml),
записывает только проверенные файлы в
`~/.gaze-engine-lab/gaze-estimation-adas-0002/FP32/` и не скачивает их повторно,
пока хеши совпадают. `Engine` перепроверяет их при запуске и работает без сети.
Веса не входят в репозиторий и не распространяются с лабораторией.

## Контракт и координаты

- `infer(frame_bgr, points, geometry)` принимает исходный неотзеркаленный
  BGR-кадр `uint8` (`H×W×3`), массив `N×2` точек MediaPipe в пикселях
  того же кадра и кортеж из 10 элементов как в `gaze_desktop.vision`:
  два признака радужки для каждого глаза, `yaw`, `pitch`, `roll` в радианах,
  `face_x`, `face_y`, `face_scale`. Из кортежа сеть использует только позу.
- OMZ называет `left_eye_image` глаз **слева в кадре** (MediaPipe 33/133),
  `right_eye_image` — справа (362/263). Это следует из
  [сопоставления точек в демо](https://github.com/openvinotoolkit/open_model_zoo/blob/2024.6.0/demos/gaze_estimation_demo/cpp/src/face_inference_results.cpp)
  и [иллюстрации OMZ с нумерацией](https://github.com/openvinotoolkit/open_model_zoo/blob/2024.6.0/models/intel/facial-landmarks-35-adas-0002/assets/landmarks_illustration.png).
  Квадрат со стороной `1.8 × расстояние между уголками` центрируется между ними.
  В сеть подаётся BGR `float32`, NCHW `1×3×60×60`, значения 0–255.
- Из описания позы в `vision.py` восстанавливается поворот
  `Rz(roll) Ry(yaw) Rx(pitch)`. В базисе
  [OMZ](https://github.com/openvinotoolkit/open_model_zoo/blob/2024.6.0/models/intel/head-pose-estimation-adas-0001/README.md)
  (к камере, вправо, вверх) извлекаются углы для `Rz(yaw) Ry(pitch) Rx(-roll)`.
  Как в [официальном демо](https://github.com/openvinotoolkit/open_model_zoo/blob/2024.6.0/demos/gaze_estimation_demo/cpp/src/gaze_estimator.cpp),
  кропы поворачиваются в OpenCV на `+roll` в градусах, сеть получает
  `[yaw, pitch, 0]` в градусах, а её ответ поворачивается обратно на `-roll`
  в плоскости XY после нормализации.
- Результат — одномерный `np.ndarray` `float32`, ровно `[gx, gy, gz]`:
  `gx` положителен вправо в кадре, `gy` вверх, `gz` направлен от середины
  между глазами к камере ([карточка модели](https://github.com/openvinotoolkit/open_model_zoo/blob/2024.6.0/models/intel/gaze-estimation-adas-0002/README.md)).
  Норма равна 1. Некорректные данные кадра, отсутствующий кроп или
  вырожденный вектор дают `None`. Один экземпляр рассчитан на один рабочий
  поток; `close()` освобождает запрос и допускает повторный вызов.

## Проверка без камеры

В `gaze_desktop/EXPERIMENTS.md` сравнивались FP32 и FP16-INT8. Старая
реализация сравнения использовала одинаковое предобрабатывание для обеих
точностей, но меняла местами входы глаз относительно демо OMZ, напрямую
передавала углы MediaPipe в градусах и не компенсировала roll. Поэтому для
адаптера выбран FP32; цифры старого сравнения не характеризуют точность
текущего адаптера.

Первые 100 кадров `aaaglaza/test_gaze.mp4` через `Analyzer`: геометрический
фильтр пропустил 57 кадров, ADAS вернул 57 конечных единичных векторов.
После 20 прогревов, на 228 повторных вызовах `Engine.infer` (включая
подготовку кропов, без MediaPipe): CPU, медиана 2,50 мс, P95 4,41 мс.
Эталонных углов для этого прогона нет.
