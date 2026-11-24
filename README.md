# In-hand manipulation — Demo 01

Первая демо в NVIDIA Isaac Sim: четырёхпалая **Allegro Hand** поворачивает куб в ладони к заданной ориентации. Управление выполняет готовая политика NVIDIA из Isaac Lab; пальцы воздействуют на динамический куб через контакты PhysX. Обучение перед запуском не требуется.

Для выполнения политики используется PyTorch: веса сети и статистика нормализации читаются непосредственно из исходного checkpoint NVIDIA. Библиотека `rl_games` при запуске не требуется; архитектура сети и преобразование наблюдений соответствуют исходной обученной политике.

Используется задача `Isaac-Repose-Cube-Allegro-Direct-v0`: 16 управляющих сигналов и 124 наблюдения состояния симуляции. Геометрия, физика, порядок наблюдений и масштабирование действий взяты из зафиксированной версии исходной задачи.

## Окружение

| Компонент | Версия |
| --- | --- |
| Python | 3.11 |
| Isaac Sim | 5.1.0.0 |
| Isaac Lab | 2.3.0, commit `3c6e67bb5c7ada942a6d1884ab69338f57596f77` |
| PyTorch | 2.7.0, CUDA 12.8 |
| torchvision | 0.22.0 |
| h5py | 3.15.1, совместимая с HDF5 в Kit |

Нужны Windows, NVIDIA RTX GPU с рабочим драйвером, Git и доступ к интернету. Установка создаёт отдельное окружение `.venv-isaac`, загружает зависимости и ресурсы NVIDIA; для них следует оставить несколько десятков ГБ свободного места. Первый запуск также подготавливает шейдеры и кэш ресурсов.

На Windows демо использует DirectX 12: это обходит обнаруженный сбой Vulkan при запуске рендера Isaac Sim 5.1 с драйвером 621.14.

## Установка и запуск

Команды выполняются из корня проекта в PowerShell. Для установки подходит Python 3.11 через Windows Launcher (`py -3.11`) или установленный [uv](https://docs.astral.sh/uv/). С uv подходящий Python загружается автоматически.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

Если Python 3.11 установлен отдельно, его можно указать явно:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -Python C:\Python311\python.exe
```

Скрипт скачивает исходники Isaac Lab в `external/IsaacLab`, а официальную политику — в `checkpoints/allegro-repose.pth`. Версия исходников и SHA256 политики проверяются при установке; демо дополнительно проверяет SHA256 перед загрузкой модели.

Перед использованием Isaac Sim требуется принять [NVIDIA Omniverse EULA](https://docs.omniverse.nvidia.com/dev-guide/latest/common/NVIDIA_Omniverse_License_Agreement.html). Флаг `-AcceptEula` явно подтверждает принятие условий для процесса запуска; он нужен, если в окружении ещё не задано `OMNI_KIT_ACCEPT_EULA=YES`.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run-demo.ps1 -AcceptEula
```

В окне **In-hand manipulation | Demo 01** доступны:

- **Pause / resume** — пауза и продолжение управления.
- **Reset grasp** — новый эпизод с начальным размещением куба в ладони.
- **New target orientation** — новая случайная целевая ориентация.

Парящий куб рядом с кистью — визуальный указатель цели без физического взаимодействия. Куб в ладони — манипулируемый объект. После достижения цели задаётся следующая ориентация; при падении или по истечении 10 секунд симуляции эпизод автоматически начинается заново. Начальное размещение куба и перезапуск эпизода выполняет среда. Демонстрация показывает переориентацию уже размещённого в кисти объекта.

## Проверка и видео

Проверка на GPU без окна, 1200 управляющих шагов — примерно 40 секунд модельного времени:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run-demo.ps1 -AcceptEula -SmokeTest
```

При успешной проверке процесс возвращает код `0`, при невыполненных критериях — `1`. Проверяется завершение всех шагов, отсутствие некорректных чисел, доля шагов без зарегистрированного падения не менее 80%, физический поворот удерживаемого куба не менее 20° в одном эпизоде и хотя бы одна достигнутая цель. Изменение ориентации при автоматическом или ручном сбросе исключается из оценки поворота.

Запись первых 600 шагов, примерно 20 секунд модельного времени:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run-demo.ps1 -AcceptEula -Headless -Steps 600 -Video
```

По умолчанию результаты сохраняются в `artifacts/latest`:

| Файл | Содержимое |
| --- | --- |
| `metrics.json` | Цели, падения, доля удержания, поворот и результаты критериев smoke test |
| `telemetry.csv` | Положение и ориентация куба, цель и флаги состояния на каждом шаге |
| `preview.mp4` | Видео при запуске с `-Video` |
| `preview.png` | Кадр на шаге 120 при записи видео |

Новый запуск использует ту же папку. Для отдельных результатов передайте `-OutputDir artifacts\run-02`. Для повторяемого начального состояния доступен `-Seed 42`; точное совпадение траекторий зависит от оборудования и физического движка. Headless-режим требует конечного числа шагов через `-Steps` или `-SmokeTest`.

Проверка метрик и инференса политики без запуска симулятора:

```powershell
.\.venv-isaac\Scripts\python.exe -m unittest discover -s tests -v
```

Проверено 24 ноября 2026 на RTX 4090: 1200 шагов / 40 секунд симуляции, 60 достигнутых целей, 0 падений, все состояния конечны; `smoke_passed=true`. Отдельно проверены видео: 600 кадров, 30 FPS, 1280×800, и 11 автоматических тестов. Результаты прогона — в `artifacts/latest/metrics.json`, видео — в `artifacts/latest/preview.mp4`.

## Область применения и источники

Политика получает полное состояние симуляции, включая позу объекта; изображения с камеры не являются её входом. Проект воспроизводит готовую политику и добавляет панель управления, запись и измерения. Обучение новой политики и перенос на физическую кисть в эту демо не входят.

- [Исходная конфигурация Allegro Hand и задачи](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/direct/allegro_hand/allegro_hand_env_cfg.py).
- [Физика и управление in-hand среды](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/direct/inhand_manipulation/inhand_manipulation_env.py).
- [Релиз Isaac Lab 2.3.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.0) и [установка Isaac Sim 5.1 через Python](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html).
- [Официальный checkpoint NVIDIA](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/PretrainedCheckpoints/rl_games/Isaac-Repose-Cube-Allegro-Direct-v0/checkpoint.pth), SHA256: `6b7bf7e66bd0099ec94f435497e86b7b521c21830c520529daf72013038e63d9`.
- [Лицензия Isaac Lab, BSD-3-Clause](https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/LICENSE); использование Isaac Sim и загружаемых ресурсов регулируют соответствующие условия NVIDIA, включая [Omniverse EULA](https://docs.omniverse.nvidia.com/dev-guide/latest/common/NVIDIA_Omniverse_License_Agreement.html).
