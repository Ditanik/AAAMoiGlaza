# АААМоиГлаза · интеграционная версия

## Итерации

| Папка | Состояние | Запуск из корня |
|---|---|---|
| [00-baseline](iterations/00-baseline) | Исходный код из main на 0cac8c8 без вложенной копии и тестовых медиа | `python iterations/00-baseline/app.py --camera 0` |
| [01-personal](iterations/01-personal) | Текущая версия с автоматическим выбором камеры и персонализацией | `python iterations/01-personal/launch.py` |
| [02-grouped](iterations/02-grouped) | План двухуровневой раскладки | Пока без запуска |
| [03-firefly](iterations/03-firefly) | Светлячок, проверка в разных позах и двухуровневая клавиатура | `python iterations/03-firefly/firefly.py` |
| [04-focus](iterations/04-focus) | Три раунда, стрелки и живой прогноз между раундами | `python iterations/04-focus/firefly.py` |
| [05-adaptive](iterations/05-adaptive) | Дообучение в разных позах, сравнение моделей | `python iterations/05-adaptive/firefly.py` |
| [06-auto](iterations/06-auto) | Автообучение, контроль рук и сбор в движении | `python iterations/06-auto/firefly.py` |

Держи настройки и результаты калибровки в папке своей версии. Запускай по одной версии на камеру. В legacy/nested-copy сохранён старый дубликат из исходного репозитория.

## Запуск 01-personal

В PowerShell из папки с этим README выполни команды для Windows и Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r iterations/01-personal/requirements.txt
.\.venv\Scripts\python.exe iterations/01-personal/launch.py
```

Запуск подбирает камеру и открывает клавиатуру с собственным движком. Для выбора по имени дополнительно установи pygrabber. Чтобы осмотреть интерфейс без камеры, запусти `iterations/01-personal/app.py --keys --no-camera` тем же Python.

## Дополнительные режимы

- `iterations/01-personal/launch.py collector` собирает локальный датасет по движущейся мишени.
- `iterations/01-personal/launch.py incubator` включает фоновую работу с камерой, отслеживает клики мыши и сохраняет фрагменты изображений глаз в iterations/01-personal/datasets/crops. Запускай осознанно и закрывай через значок в трее.
- Для альтернативного движка установи eyeGestures==4.0.0 и запусти `iterations/01-personal/app.py --engine eyegestures --camera 0`, указав индекс своей камеры.

Калибровка, история ввода, датасеты и персональная модель остаются в папке приложения. Не пересылай папку после использования. Онлайн-обучение в клавиатуре по умолчанию выключено.

## Проверка без камеры

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
Get-ChildItem iterations/01-personal/test_*.py | ForEach-Object {
    & .\.venv\Scripts\python.exe $_.FullName
    if ($LASTEXITCODE) { throw $_.Name }
}
```

Тесты на синтетических данных проверяют логику. Для оценки точности ввода нужна живая проверка на своей камере.
