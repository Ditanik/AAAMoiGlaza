# АААМоиГлаза · интеграционная версия

Распакуй архив целиком. В PowerShell из папки с этим README выполни команды для Windows и Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r aaaglaza/requirements.txt
.\.venv\Scripts\python.exe aaaglaza/launch.py
```

Запуск подбирает камеру и открывает клавиатуру с собственным движком. Для выбора по имени дополнительно установи pygrabber. Чтобы осмотреть интерфейс без камеры, запусти `aaaglaza/app.py --keys --no-camera` тем же Python.

## Дополнительные режимы

- `aaaglaza/launch.py collector` собирает локальный датасет по движущейся мишени.
- `aaaglaza/launch.py incubator` включает фоновую работу с камерой, отслеживает клики мыши и сохраняет фрагменты изображений глаз в aaaglaza/datasets/crops. Запускай осознанно и закрывай через значок в трее.
- Для альтернативного движка установи eyeGestures==4.0.0 и запусти `aaaglaza/app.py --engine eyegestures --camera 0`, указав индекс своей камеры.

Калибровка, история ввода, датасеты и персональная модель остаются в папке приложения. Не пересылай папку после использования. Онлайн-обучение в клавиатуре по умолчанию выключено.

## Проверка без камеры

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
Get-ChildItem aaaglaza/test_*.py | ForEach-Object {
    & .\.venv\Scripts\python.exe $_.FullName
    if ($LASTEXITCODE) { throw $_.Name }
}
```

Тесты на синтетических данных проверяют логику. Для оценки точности ввода нужна живая проверка на своей камере.
