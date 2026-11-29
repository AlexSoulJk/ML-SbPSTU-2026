# Пользовательский режим — этап U1

На этом этапе доступны карта, выбор точки с фиксированным AOI 2 × 2 км,
история выбранных участков и проверка наличия серверных ресурсов.
Анализ, события, снимки, Compare и PDF подключаются этапами U2/U3.
Кнопки анализа и Compare пока отключены; фиктивные predictions не создаются.

## Локальный запуск

Из корня репозитория:

```powershell
.\.venv\Scripts\python.exe Scripts\ResearchTool\run_local.py
```

В консоли выводится фактический порт. Например:

- `http://127.0.0.1:8000/` — пользовательская карта;
- `http://127.0.0.1:8000/?mode=research` — прежний research-интерфейс.

Между ними можно перейти ссылкой в заголовке. Пользовательские выборы лежат
в `Scripts/ResearchTool/Data/user/user.sqlite`, отдельно от research SQLite.
Этот каталог исключён из Git.

## Docker-демонстрация

Docker Desktop должен работать в режиме Linux containers. Из корня:

```powershell
docker compose up --build -d
```

Открыть `http://localhost:8080`. Контейнер запускается один раз перед демонстрацией.
Клики по карте создают запросы к работающему backend, а не новые контейнеры.

Проверить запуск без окна Docker Desktop:

```powershell
docker compose ps --all
docker compose logs --tail 50 forest-user
```

`Up (healthy)` означает, что сервер работает; `Created` — контейнер создан, но ещё
не запущен. Если Windows запрещает привязку порта 8080, выбрать другой порт:

```powershell
$env:FOREST_USER_PORT = "8090"
docker compose up -d
```

Тогда открыть `http://127.0.0.1:8090`. Для постоянной настройки добавить
`FOREST_USER_PORT=8090` в корневой `.env`.

В этом профиле research API и его кэш недоступны; research SQLite не открывается.

Для Docker используются CPU-варианты PyTorch и
[XGBoost](https://xgboost.readthedocs.io/en/latest/install.html#minimal-installation-cpu-only).
NumPy/scikit-learn/XGBoost закреплены по окружению v2 artifacts. Общие зависимости
вынесены в `requirements-common.txt`; локальный research сохраняет прежний набор.
Установка использует BuildKit pip cache и повторные/возобновляемые загрузки
[pip](https://pip.pypa.io/en/stable/cli/pip/#cmdoption-resume-retries), чтобы сетевой
обрыв не требовал заново скачивать все пакеты.

История хранится в volume `forest-user-history`, производный cache — в
`forest-user-cache`. Обычные `docker compose stop` / `docker compose up -d`
сохраняют volumes. `docker compose down -v` удалит их, поэтому для обычного
перезапуска эта команда не нужна.

### Подготовленные ресурсы

Compose подключает в контейнер read-only каталоги:

- `Scripts/ResearchTool/Data/forest/models` → `/resources/models`;
- `Scripts/ResearchTool/Data/cache/forest/hansen/GFC-2025-v1.13/lossyear`
  → `/resources/hansen`;
- `checkpoints/models--chendelong--RemoteCLIP/snapshots/bf1d8a3ccf2ddbf7c875705e46373bfe542bce38`
  → `/resources/checkpoints`.

Модели v2, checkpoint и исходные тайлы нужно подготовить до запуска.
Отсутствующий bind-каталог не создаётся молча: Compose выдаёт ошибку пути.
Для других расположений изменить `source` соответствующего mount в compose.yaml.

Из корневого `.env` Compose передаёт только `CDSE_SH_CLIENT_ID` и
`CDSE_SH_CLIENT_SECRET`. Файл `.env` не копируется в образ. Сборка получает только
код backend/frontend и зависимости, без Data, TestData, checkpoints и разметки.

На U1 preflight проверяет наличие artifacts/manifest, checkpoint, файлов тайлов
и credentials. Это проверка подготовки файлов, а не успешного inference или
валидности CDSE credentials. Полная проверка моделей и источников входит в U2.

### Конфигурация backend

- `RESEARCH_TOOL_PROFILE=local` — локальный user + research, default;
- `RESEARCH_TOOL_PROFILE=user` — только пользовательский профиль;
- `FOREST_USER_DATA_DIR`, `FOREST_USER_CACHE_DIR` — отдельные writable-каталоги;
- `FOREST_USER_MODELS_DIR`, `FOREST_USER_HANSEN_DIR`, `REMOTECLIP_CHECKPOINT`
  — подготовленные серверные ресурсы.

`FOREST_USER_HANSEN_DIR` указывает непосредственно на каталог исходных loss-year
TIFF: например `60N_030E.tif`. Производные masks/previews источниками не считаются.
Preflight выбранного AOI учитывает соседние тайлы на его границах.
Абсолютные пути и значения credentials не выдаются публичным API.

## Проверка U1

1. Открыть пользовательскую карту. Samples, DB Sync и разметки на ней нет.
2. Нажать на карту в подготовленном покрытии: появятся marker, AOI и координаты;
   участок сохранится в истории, если доступны все необходимые ресурсы.
3. Выбрать вторую точку и открыть первую из истории. Координаты и рамка должны
   соответствовать выбранной записи, событий/предсказаний пока нет.
4. Открыть и закрыть Layers, скрыть/вернуть Info, переключить подложку.
   Кнопки находятся в одном ряду, Layers открывается только одной кнопкой.
5. Перезагрузить страницу/перезапустить backend: история остаётся доступной.
6. При локальном запуске открыть research-ссылку и проверить прежнюю точку,
   её Sentinel/Hansen overlay и Compare. В Docker research-ссылки нет.
7. Слева внизу кнопка готовности: зелёная галка при доступных ресурсах, красный
   восклицательный знак при блокирующей проблеме. По нажатию открывается список
   проверок с красными точками у недоступных пунктов, включая покрытие региона.
8. Выбрать точку вне покрытия: рядом с кнопкой появляется «Для этого региона пока
   нет данных», расчёт отключён, запись в историю не добавляется. При выборе
   подходящей точки предупреждение исчезает. Служебных сообщений об этапах в UI нет.

Политика удаления производного cache через 7 дней согласована в ТЗ и реализуется
в U3. На U1 создаются только служебные записи выбора участка, без imagery downloads.
