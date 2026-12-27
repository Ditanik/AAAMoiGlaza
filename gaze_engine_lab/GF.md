# GazeFollower 1 — MGazeNet

Адаптер Python-версии [GazeFollower 1.1.1](https://github.com/GanchengZhu/GazeFollower/tree/2c06eb53d502eb38ed85e1eac8aac41f0c842754) (Gancheng Zhu и соавторы, [статья](https://doi.org/10.1145/3729410)).
Использует штатную модель `base.mnn`, обученную на 7 млн изображений.
Код подготовки данных и SVR адаптирован из этого же релиза: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Установка и проверка

В Windows из `lab/`, в существующем окружении Python 3.13 x64:

```powershell
..\labenv\Scripts\python.exe -m pip install --only-binary=:all: --no-deps MNN==3.6.2
..\labenv\Scripts\python.exe -m gaze_engine_lab.gf_fetch
..\labenv\Scripts\python.exe -m unittest gaze_engine_lab.test_gf -v
```

Для адаптера используются уже установленные NumPy и OpenCV. Проверено с
`numpy==2.5.5`, `opencv-contrib-python==5.1.0.95`, `mediapipe==1.5.0`.
Тест реального вывода использует фото и MediaPipe-модель из `aaaglaza/`.

Файл весов скачивается напрямую из закреплённого коммита авторов в
`~/.gaze-engine-lab/gazefollower-1.1.1-base.mnn`. Размер `6245556` байт;
SHA-256 `2f96b95275fe6d7b79e98df3237ebb96e15ef5522c96968f08167da7e1954a96`.
Хеш сверён с `base.mnn` из [официального колеса PyPI 1.1.1](https://pypi.org/project/gazefollower/1.1.1/#files), чья контрольная сумма также проверена.
`gf_fetch` проверяет файл до записи, `Engine` повторно проверяет кеш перед загрузкой.
Весов в репозитории нет.

## Вход и выход

- `Engine().infer(frame_bgr, points, geometry)` принимает кадр `uint8 (H,W,3)`
  и массив `points` формы `(N,2)` в пикселях **того же** кадра и в порядке
  MediaPipe (468 или 478 точек). При отсутствии лица можно передать `None`.
  `geometry` из 10 элементов — часть общей сигнатуры лаборатории;
  в MGazeNet этот аргумент не подаётся.
- Входы MNN: RGB лицо `224×224`, два RGB глаза `112×112`, NHWC, деление
  на 255; правая на изображении область (точки 362–263) отражается.
  Ещё 12 значений — по `(w/W, h/H, x/W, y/H)` для лица, левого и правого
  глаза на изображении. Рамки копируют логику upstream для покадровой
  обработки; разметка MediaPipe приходит от лаборатории, без запуска
  отдельного детектора и без upstream-сглаживания рамок.
- Выход `output_0` — одномерный `float32[258]`: `[0:2]` — сырые оценки
  `(x, y)` модели, `[2:258]` — обученные признаки. Сырые оценки не являются
  координатами экрана. В калибровку идёт весь вектор в исходном порядке,
  без стандартизации. Отсутствие лица, недопустимые кропы и невалидный
  выход дают `None`. `close()` освобождает ссылки на MNN.

## Штатная калибровка

```python
from gaze_engine_lab.gf import NativeCalibration

# X: (N, 258) — валидные кадры фиксаций; Y: (N, 2) — цели, нормированные по экрану.
calibration = NativeCalibration().fit(X, Y)
xy = calibration.predict(feature)  # (2,), без ограничения диапазона
xy_batch = calibration.predict(X)  # (N, 2)
profile_xml = calibration.dumps()
calibration = NativeCalibration.loads(profile_xml)
```

Цели передаются в долях ширины и высоты, начало в левом верхнем углу
экрана. Два независимых OpenCV EPS-SVR с RBF обучаются с параметрами
upstream: `C=1`, `gamma=0.005`, `p=0.001`, до `10000` итераций. Используйте
отдельные точки для оценки точности. Лаборатория отвечает за сбор
фиксаций, положение мишеней и показ курсора; класс реализует отображение
в экранные координаты и сохраняется в локальном профиле как XML-строка.
