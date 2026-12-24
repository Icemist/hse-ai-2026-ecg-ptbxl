# Чекпоинт 4. Ручная проверка сервиса

Сервис принимает ЭКГ, получает прогноз логистической регрессии из ЧП3 и сохраняет его в личной истории пользователя. Эта последовательность показывает работу API через Swagger и PowerShell 5.1/7. Команды относятся к корню репозитория и отдельному Compose-проекту `ecg-checkpoint4-demo`.

Все участники команды относятся к группе BASE. Шесть дополнений BASE сведены в таблицу в конце документа. `/stats` выполнен дополнительно к ним.

## Данные и модель

Сервис использует `models/baseline.pkl`: модель `logreg-stat48-v1` на 48 статистических признаках. Этот файл создаёт [ML_baseline.ipynb](../notebooks/ML_baseline.ipynb). Расширенная LR и CNN из других исследований не подменяют модель API.

Подготовка окружения, данных и ноутбука:

```powershell
uv sync --locked --extra service --no-group train
uv run --locked --extra service --no-group train python scripts/download_checkpoint2.py
uv run --locked --extra service --no-group train jupyter lab
```

`ML_baseline.ipynb` обучает LR на тренировочных фолдах и сохраняет файл модели. Torch в этом ноутбуке и сервисе не используется; группа `train` здесь отключена. Загрузчик готовит `records100`, `ptbxl_database.csv` и `scp_statements.csv` в `data/raw/ptb-xl/`. Существующие данные и модель подходят для дальнейших шагов без повторного обучения.

```powershell
Test-Path models/baseline.pkl
Test-Path data/raw/ptb-xl/ptbxl_database.csv
Test-Path data/raw/ptb-xl/scp_statements.csv
```

Ожидается три значения `True`. Модель и исходные сигналы остаются локальными файлами. Настройка Python, uv и Docker описана в [setup.md](setup.md).

## Окружение и отдельный проект

В существующем `.env` сохраняются прежние значения. Следующий блок создаёт новый `.env` только при его отсутствии; секреты не печатаются в терминале.

```powershell
$Project = 'ecg-checkpoint4-demo'
$Api = 'http://127.0.0.1:8000'
$Utf8 = [System.Text.UTF8Encoding]::new($false)
New-Item -ItemType Directory -Force outputs | Out-Null

if (-not (Test-Path -LiteralPath .env)) {
    $jwtSecret = uv run --locked --extra service --no-group train python -c "import secrets; print(secrets.token_urlsafe(32))"
    $postgresPassword = uv run --locked --extra service --no-group train python -c "import secrets; print(secrets.token_urlsafe(32))"
    $envText = "JWT_SECRET=$jwtSecret`nPOSTGRES_PASSWORD=$postgresPassword`nMODEL_FILE=./models/baseline.pkl`n"
    [System.IO.File]::WriteAllText((Join-Path (Get-Location) '.env'), $envText, $Utf8)
    Remove-Variable jwtSecret, postgresPassword, envText
}
```

Шаблон настроек находится в [.env.example](../.env.example). Пустые `JWT_SECRET` или `POSTGRES_PASSWORD` приводят к сообщению Compose о незаполненной настройке. `MODEL_FILE` указывает на существующий файл модели. `.env`, `outputs/`, данные и веса исключены из Git и контекста Docker. Пароль, созданный через `token_urlsafe`, подходит для адреса подключения PostgreSQL без дополнительного кодирования.

```powershell
docker compose -p $Project up --build -d --wait
docker compose -p $Project ps
```

Ожидаются два работающих сервиса: `api` и `db`. Проект использует собственный том PostgreSQL. API опубликован только на `127.0.0.1:8000`; порт БД остаётся во внутренней сети. При занятом порте запуск сообщает об ошибке привязки.

## Готовность и Swagger

```powershell
curl.exe -sS -i "$Api/health"
curl.exe -sS -i "$Api/info"
Start-Process "$Api/docs"
```

`GET /health` возвращает `200`:

```json
{"status":"ok","model_version":"logreg-stat48-v1"}
```

Это подтверждает загрузку модели и выполнение `SELECT 1` в БД. `/info` возвращает `200`, пять классов NORM, MI, STTC, CD, HYP, частоту 100 Гц, форму `[1000,12]`, единицы mV и порог 0,5.

В Swagger видны маршруты, схемы `ForwardRequest`, `ForwardResponse`, `HistoryPage`, `ErrorResponse` и параметры истории. `Try it out` для `/health` и `/info` даёт те же ответы. Кнопка **Authorize** показывает вход по email в поле username и паролю; секрет подписи JWT в это окно не передаётся.

## Пользователи и токены

Уникальные адреса позволяют повторять сценарий на сохранённом томе. У Alice домен намеренно записан как `EXAMPLE.COM`.

```powershell
$RunId = [Guid]::NewGuid().ToString('N').Substring(0, 10)
$AliceMail = "alice-$RunId@EXAMPLE.COM"
$AliceCanonical = "alice-$RunId@example.com"
$BobMail = "bob-$RunId@example.com"
$DemoPassword = [Guid]::NewGuid().ToString('N')

$AliceJson = @{email=$AliceMail; password=$DemoPassword} | ConvertTo-Json -Compress
$BobJson = @{email=$BobMail; password=$DemoPassword} | ConvertTo-Json -Compress
[System.IO.File]::WriteAllText((Join-Path (Get-Location) 'outputs/alice-register.json'), $AliceJson, $Utf8)
[System.IO.File]::WriteAllText((Join-Path (Get-Location) 'outputs/bob-register.json'), $BobJson, $Utf8)

curl.exe -sS -o outputs/alice-created.json -w '%{http_code}\n' -H 'Content-Type: application/json' --data-binary '@outputs/alice-register.json' "$Api/register"
curl.exe -sS -o outputs/bob-created.json -w '%{http_code}\n' -H 'Content-Type: application/json' --data-binary '@outputs/bob-register.json' "$Api/register"
$Alice = Get-Content -Raw -Encoding UTF8 outputs/alice-created.json | ConvertFrom-Json
$Bob = Get-Content -Raw -Encoding UTF8 outputs/bob-created.json | ConvertFrom-Json
$Alice | Format-List id, email
$Bob | Format-List id, email
```

Оба запроса выводят код `201`. В ответе Alice домен становится `example.com`; ID назначает БД, поэтому они не привязаны к числам 1 и 2. Повторный запрос с тем же email возвращает `409` и `{"detail":"User with this email already exists"}`:

```powershell
curl.exe -sS -i -H 'Content-Type: application/json' --data-binary '@outputs/alice-register.json' "$Api/register"
```

Токены хранятся в переменных PowerShell. Функция ниже возвращает строку токена, которую принимает присваивание; полный JWT не выводится.

```powershell
function Get-DemoToken {
    param([string]$Email)
    $Reply = Invoke-RestMethod -Method Post -Uri "$Api/token" -ContentType 'application/x-www-form-urlencoded' -Body @{username=$Email; password=$DemoPassword}
    $Reply.access_token
}

$TokenA = Get-DemoToken $AliceMail
$TokenACanonical = Get-DemoToken $AliceCanonical
$TokenB = Get-DemoToken $BobMail
```

Оба варианта адреса Alice дают `200`. Ответ имеет поля `access_token` и `token_type="bearer"`. Два вызова `/token` могут вернуть разные строки для одного пользователя. `sub` содержит ID пользователя, `exp` задаёт срок 30 минут. Приём JWT проверяет подпись, наличие обоих полей и срок действия.

Неверный формат email и неправильный пароль возвращают `401` с одинаковым сообщением:

```powershell
curl.exe -sS -i --data-urlencode 'username=not-an-email' --data-urlencode 'password=wrong-password' "$Api/token"
curl.exe -sS -i --data-urlencode "username=$AliceCanonical" --data-urlencode 'password=wrong-password' "$Api/token"
```

В Swagger окно **Authorize** использует значения `$AliceMail` и `$DemoPassword`. Копирование одного значения в буфер через `Set-Clipboard -Value $DemoPassword` позволяет вставить пароль без печати в терминале. Пароль и токены относятся к локальным демопользователям.

## Реальная ЭКГ и локальная модель

Экспорт использует ЭКГ №9 из тестового фолда. Формат запроса: 1000 отсчётов по 12 отведениям в mV, `sampling_rate=100`.

```powershell
uv run --locked --extra service --no-group train python scripts/export_api_example.py --ecg-id 9 --output outputs/api_request.json

1..3 | ForEach-Object {
    curl.exe -sS -o outputs/alice-forward.json -w '%{http_code}\n' -H "Authorization: Bearer $TokenA" -H 'Content-Type: application/json' --data-binary '@outputs/api_request.json' "$Api/forward"
}
curl.exe -sS -o outputs/bob-forward.json -w '%{http_code}\n' -H "Authorization: Bearer $TokenB" -H 'Content-Type: application/json' --data-binary '@outputs/api_request.json' "$Api/forward"
$ForwardA = Get-Content -Raw -Encoding UTF8 outputs/alice-forward.json | ConvertFrom-Json
$ForwardA | ConvertTo-Json -Depth 6
```

Ожидается четыре кода `200`, три записи Alice и одна Bob. Каждый вызов сохраняется отдельно, в том числе при повторной отправке одной ЭКГ. Пример ответа проверенной модели, вероятности округлены:

```json
{"model_version":"logreg-stat48-v1","probabilities":{"NORM":0.563161,"MI":0.450930,"STTC":0.522050,"CD":0.228083,"HYP":0.171341},"labels":["NORM","STTC"],"threshold":0.5}
```

Повторное обучение может изменить вероятности. Следующее сравнение использует тот же локальный файл модели и тот же JSON, поэтому проверяет передачу данных и результат инференса без привязки к округлённому примеру:

```powershell
@'
import json
import os
from pathlib import Path
import numpy as np
from ecg_ptbxl.baseline import load_model, predict_signal
request = json.loads(Path('outputs/api_request.json').read_text(encoding='utf-8-sig'))
actual = json.loads(Path('outputs/alice-forward.json').read_text(encoding='utf-8-sig'))
model_path = Path(os.environ.get('MODEL_FILE') or 'models/baseline.pkl')
expected = predict_signal(load_model(model_path), np.asarray(request['signal']))
difference = max(abs(expected[k] - actual['probabilities'][k]) for k in expected)
print({'max_probability_difference': difference})
assert difference < 1e-7
'@ | uv run --locked --env-file .env --extra service --no-group train python -
```

Ожидается разница менее `1e-7`. Команда читает `MODEL_FILE` из того же `.env`, что Compose, и сохраняет существующую настройку пути. Порядок отведений в JSON совпадает с `/info`: I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6.

## Валидация запроса

Здесь токен Alice действителен, а сигнал содержит только один отсчёт. JSON передаётся файлом, что сохраняет кавычки в PowerShell 5.1 и 7.

```powershell
$BadJson = '{"signal":[[0,0,0,0,0,0,0,0,0,0,0,0]],"sampling_rate":100}'
[System.IO.File]::WriteAllText((Join-Path (Get-Location) 'outputs/bad-request.json'), $BadJson, $Utf8)
curl.exe -sS -i -H "Authorization: Bearer $TokenA" -H 'Content-Type: application/json' --data-binary '@outputs/bad-request.json' "$Api/forward"
```

Ожидается `422`: `detail` содержит список нарушений с `loc=["body","signal"]`. Предсказание не сохраняется. В `/docs` тот же пример доступен через `Try it out` у `/forward` после Authorize. Без действующего JWT этот маршрут возвращает `401` ещё до вызова модели.

## Владельцы, фильтр и две страницы

Функция читает личную историю. Значение по умолчанию содержит до 100 строк в порядке от старых к новым.

```powershell
function Get-DemoHistory {
    param([string]$Token, [string]$Query = 'order=asc&limit=100&offset=0')
    curl.exe -sS -H "Authorization: Bearer $Token" "$Api/history?$Query" | ConvertFrom-Json
}
$BeforeA = Get-DemoHistory $TokenA
$BeforeB = Get-DemoHistory $TokenB
$BeforeA | Select-Object total, limit, offset, has_next
$BeforeB | Select-Object total, limit, offset, has_next

$CountsSql = "SELECT u.id, count(DISTINCT p.id) AS predictions, count(l.label) AS labels FROM users u LEFT JOIN predictions p ON p.user_id=u.id LEFT JOIN prediction_labels l ON l.prediction_id=p.id WHERE u.id IN ($($Alice.id),$($Bob.id)) GROUP BY u.id ORDER BY u.id"
docker compose -p $Project exec -T db psql -U ecg -d ecg -c $CountsSql
```

Ожидаются `total=3` у Alice и `total=1` у Bob. SQL показывает для Alice три прогноза и 15 строк меток, для Bob один прогноз и пять строк меток. Запрос ограничен ID этих двух пользователей, поэтому прежние записи тома не влияют на результат. Одна и та же ЭКГ не объединяет истории пользователей.

```powershell
$Query = 'model_version=logreg-stat48-v1&order=asc&limit=2'
if (@($ForwardA.labels).Count -gt 0) {
    $Label = [Uri]::EscapeDataString([string]$ForwardA.labels[0])
    $Query += "&label=$Label&min_probability=0.5"
}
$Page1 = Get-DemoHistory $TokenA "$Query&offset=0"
$Page2 = Get-DemoHistory $TokenA "$Query&offset=2"
$Page1.items | Select-Object id, created_at, labels
$Page2.items | Select-Object id, created_at, labels
$AllIds = @($Page1.items.id) + @($Page2.items.id)
if (($AllIds -join ',') -ne ($BeforeA.items.id -join ',')) { throw 'Pagination mismatch' }
Get-DemoHistory $TokenA "$Query&offset=3"
Get-DemoHistory $TokenA 'model_version=unknown&limit=2&offset=0'
```

Фильтр применяется до пагинации. В первых двух страницах находятся все три ID Alice без повторов и пропусков; `has_next` равен `true`, затем `false`. Страница с `offset=3` содержит `items=[]`, сохраняя `total=3`; неизвестная версия даёт `total=0` и `items=[]`. При одинаковых датах дополнительный порядок задаёт `id`.

`min_probability` относится только к меткам, прошедшим порог модели. Поэтому положительный пример использует метку из фактического `labels`, а не произвольный класс. Остальные параметры: `created_from`, `created_to` в ISO 8601 и `order=desc`. Для дат подходит суффикс `Z`; значение с `+00:00` передаётся через URL-кодирование.

```powershell
curl.exe -sS -i -H "Authorization: Bearer $TokenA" "$Api/history?limit=0"
curl.exe -sS -i -H "Authorization: Bearer $TokenA" "$Api/history?limit=-1"
curl.exe -sS -i -H "Authorization: Bearer $TokenA" "$Api/history?offset=-1"
```

Ожидается `422` для каждого запроса.

## Отказ JWT сохраняет заполненную историю

До проверок обе истории сохраняются в памяти для сравнения. Отрицательные HTTP-ответы обрабатывает `curl.exe`: в отличие от `Invoke-RestMethod`, он выводит код и JSON, не прерывая последовательность из-за `401`.

```powershell
$BeforeAJson = $BeforeA | ConvertTo-Json -Depth 12 -Compress
$BeforeBJson = $BeforeB | ConvertTo-Json -Depth 12 -Compress
curl.exe -sS -i -X DELETE "$Api/history"
curl.exe -sS -i -X DELETE -H 'Authorization: Bearer invalid' "$Api/history"

$Expired = @"
import jwt
from service.auth import jwt_secret
print(jwt.encode({'sub':str($($Alice.id)),'exp':1},jwt_secret(),algorithm='HS256'))
"@ | docker compose -p $Project exec -T api python -
curl.exe -sS -i -X DELETE -H "Authorization: Bearer $Expired" "$Api/history"

$AfterAJson = Get-DemoHistory $TokenA | ConvertTo-Json -Depth 12 -Compress
$AfterBJson = Get-DemoHistory $TokenB | ConvertTo-Json -Depth 12 -Compress
if ($AfterAJson -ne $BeforeAJson -or $AfterBJson -ne $BeforeBJson) { throw 'History changed after 401' }
```

Все три удаления возвращают `401`, обе истории остаются прежними. Истёкший тестовый JWT подписан внутри собственного контейнера с `exp=1`; время Windows, код сервиса и срок обычных токенов не меняются. Переменная `$Expired` принимает результат без печати, секрет подписи не выводится. `GET /history` и `POST /forward` используют ту же проверку JWT.

## Статистика вызовов

```powershell
$Stats = curl.exe -sS "$Api/stats" | ConvertFrom-Json
$Stats | Select-Object total_calls, uptime_seconds, sample_limit
$Stats.latency
$Stats.routes | Where-Object { $_.path -eq '/forward' } | ConvertTo-Json -Depth 6
```

Счётчики содержат успешные запросы и ошибки `401/422`. Квантили p50/p95/p99 измеряются в миллисекундах по последним 2048 ответам; счётчики вызовов не ограничены этим окном. Время включает обработку запроса сервисом, модель и БД. `/health` и `/stats` не учитываются, а `/docs`, `/openapi.json`, регистрация и вход учитываются. Поэтому `total_calls` зависит и от действий в браузере.

## Удаление своей истории и перезапуск

```powershell
curl.exe -sS -i -X DELETE -H "Authorization: Bearer $TokenA" "$Api/history"
Get-DemoHistory $TokenA
$BobAfterDelete = Get-DemoHistory $TokenB
if (($BobAfterDelete | ConvertTo-Json -Depth 12 -Compress) -ne $BeforeBJson) { throw 'Bob history changed' }
docker compose -p $Project exec -T db psql -U ecg -d ecg -c $CountsSql

docker compose -p $Project down
docker compose -p $Project up -d --wait --no-build
curl.exe -sS "$Api/stats"
```

Ожидается `200` и `{"deleted":3}`; у Alice пустая история и ноль строк меток, у Bob остаётся один прогноз с пятью строками меток. Перезапуск сохраняет тот же том. Первым API-запросом после запуска здесь является `/stats`: ожидается `total_calls=0`, поскольку проверки готовности его не увеличивают.

Следующее чтение подтверждает сохранность удаления и чужого прогноза:

```powershell
$AfterRestartA = Get-DemoHistory $TokenA
$AfterRestartB = Get-DemoHistory $TokenB
if ($AfterRestartA.total -ne 0) { throw 'Deleted records returned' }
if (($AfterRestartB | ConvertTo-Json -Depth 12 -Compress) -ne $BeforeBJson) { throw 'Bob history was not preserved' }
docker compose -p $Project exec -T db psql -U ecg -d ecg -c $CountsSql
curl.exe -sS -i -X DELETE -H "Authorization: Bearer $TokenA" "$Api/history"
```

Повторное удаление возвращает `200` и `{"deleted":0}`. Если между входом и чтением прошло более 30 минут, токен даёт `401`; новое присваивание `$TokenA = Get-DemoToken $AliceMail` и аналогичное для Bob обновляют авторизацию, сохраняя пользователей и историю. Эти запросы уже увеличивают `/stats`.

## Пользователь контейнера, миграции и таблицы

```powershell
docker compose -p $Project exec -T api id -u
docker compose -p $Project exec -T api alembic current
docker compose -p $Project exec -T db psql -U ecg -d ecg -c '\dt'
```

Ожидаются UID `10001`, ревизия `b91a6f2d8e40 (head)` и таблицы:

| Таблица | Содержимое |
|---|---|
| `users` | ID, нормализованный email, хеш пароля |
| `predictions` | Владелец, дата, версия модели, частота, порог, верхняя метка и хеш входного сигнала |
| `prediction_labels` | Вероятность, признак прохождения порога и порядок каждой метки предсказания |
| `alembic_version` | Текущая ревизия схемы, служебная таблица Alembic |

SQLAlchemy связывает прогнозы с пользователями и метками. Сам сигнал в историю не записывается. В [.dockerignore](../.dockerignore) исключены секреты и локальные артефакты; [Dockerfile](../Dockerfile) задаёт `USER 10001:10001` для target `service`, который использует Compose.

## Старая история и безопасное обновление

На чистой БД `alembic upgrade head` создаёт таблицы без пользователей и прогнозов. Первые данные появляются через `/register` и `/forward`; отдельное заполнение БД не используется. Контейнер автоматически применяет миграции перед стартом Uvicorn.

У старых анонимных записей владелец не был записан. Миграции сохраняют их ID, даты, поля и связанные вероятности с `user_id=NULL`. Они остаются только в БД, не видны в личной истории и не удаляются через пользовательский `DELETE /history`. Новые вызовы `/forward` всегда получают владельца из JWT.

Исправленная `4ffc023ebf3c` поддерживает переход заполненной `0001_create_predictions`. Ревизия `b91a6f2d8e40` обновляет также базы, где прежняя `4ffc023ebf3c` уже создала `NOT NULL`. Владельцы не назначаются по догадке. Откат к `NOT NULL` при наличии анонимных строк останавливается с объяснением; откат, теряющий сведения о владельцах заполненной БД, также заблокирован.

Для обновления ранее использованного проекта сохраняются его прежнее имя, `.env` и том. Резервная копия формируется в контейнере и копируется на хост без бинарного перенаправления PowerShell:

```powershell
docker compose -p $Project stop api
docker compose -p $Project up -d --wait db
docker compose -p $Project exec -T db pg_dump -U ecg -d ecg -F c -f /tmp/ecg-before-upgrade.dump
docker compose -p $Project cp db:/tmp/ecg-before-upgrade.dump outputs/ecg-before-upgrade.dump
docker compose -p $Project build api
docker compose -p $Project run --rm api alembic upgrade head
docker compose -p $Project up -d --wait api
```

Эта последовательность относится к обновлению существующей БД. Обычная остановка ручного демопроекта сохраняет данные:

```powershell
docker compose -p $Project down
```

Флаг `-v` удаляет том и в этом сценарии не используется.

## Как проходит предсказание

1. [main.py](../service/main.py) создаёт приложение, загружает модель один раз и подключает маршруты.
2. [schemas.py](../service/schemas.py) описывает запрос и ответ. Pydantic проверяет конечность чисел, размер 1000 x 12 и частоту 100 Гц.
3. [routes.py](../service/routes.py) получает пользователя через `Depends(current_user)` и сессию через `Depends(get_db)`. [auth.py](../service/auth.py) проверяет JWT и наличие пользователя; [db.py](../service/db.py) закрывает сессию после запроса.
4. `predict_signal` в [baseline.py](../src/ecg_ptbxl/baseline.py) извлекает 48 признаков и обращается к обученной LR.
5. [predictions.py](../service/predictions.py) создаёт ORM-записи и делает `commit`; [history.py](../service/history.py) фильтрует их по текущему владельцу.

## Дополнения BASE

| Дополнение | Код | Проверка |
|---|---|---|
| 1. Разделение модулей и `Depends` | [main.py](../service/main.py), [routes.py](../service/routes.py), [schemas.py](../service/schemas.py), [auth.py](../service/auth.py), [db.py](../service/db.py), [predictions.py](../service/predictions.py) | [test_model_api.py](../tests/test_model_api.py), [test_service_auth.py](../tests/test_service_auth.py): схемы, авторизация, прогноз и запись |
| 2. Миграции и конфигурация | [alembic/](../alembic/), [.env.example](../.env.example), [ORM](../service/models.py) | [test_history.py](../tests/test_history.py), [test_legacy_migration.py](../tests/test_legacy_migration.py): чистая БД, обновление старой истории и соответствие ORM |
| 3. Гигиена Docker | [.dockerignore](../.dockerignore), [USER в target service](../Dockerfile), [Compose](../compose.yaml) | [Проверка `id -u`](#пользователь-контейнера-миграции-и-таблицы) и Compose-прогон от 24.12.2026 |
| 4. Тесты API | [pytest в pyproject.toml](../pyproject.toml), [TestClient](../tests/test_model_api.py) | [test_model_api.py](../tests/test_model_api.py), [test_auth.py](../tests/test_auth.py), [test_service_auth.py](../tests/test_service_auth.py): `/info`, `422`, `401`, основной сценарий |
| 5. Фильтрация и пагинация | [history.py](../service/history.py): фильтры, сортировка, `limit/offset` | [test_history.py](../tests/test_history.py): две страницы, равные UTC-даты, точные ID, неверные границы и пустой результат |
| 6. Защищённое изменение БД | [JWT](../service/auth.py) и [DELETE /history](../service/history.py) | [test_service_auth.py](../tests/test_service_auth.py): отказ сохраняет обе истории, удаляется только своя, результат сохраняется после нового приложения |

`GET /stats` выполнен дополнительно по пункту программных проектов PRO. Счётчики, ограниченное окно измерений, квантили и обработка ошибок покрыты [test_stats.py](../tests/test_stats.py); эта возможность не является седьмым дополнением BASE.

## Автоматические проверки и протокол

Проверки сервиса и миграций обходятся без Torch:

```powershell
uv sync --locked --extra service --no-group train
uv run --locked --extra service --no-group train pytest -q tests/test_auth.py tests/test_history.py tests/test_model_api.py tests/test_service_auth.py tests/test_stats.py tests/test_legacy_migration.py
uv run --locked --extra service --no-group train ruff check .
uv run --locked --extra service --no-group train ruff format --check .
uv run --locked --extra service --no-group train mypy
```

Полный набор включает проверки CNN и использует группу `train` по умолчанию:

```powershell
uv sync --locked --extra service
uv run --locked --extra service pytest -q
```

В автоматическом прогоне 24.12.2026 на коде, вошедшем в `main` (`5403a0a`), прошли 53 проверки сервиса и миграций и 87 тестов всего. Ruff, проверка форматирования и mypy для сервиса и миграций завершились без ошибок. Эти числа относятся к указанной ревизии; команды показывают результат текущей копии.

Compose-прогон от 24.12.2026 подтвердил реальные ответы API, UID `10001`, схемы ошибок, нормализацию `EXAMPLE.COM`, JWT, пагинацию, удаление и повторный запуск с PostgreSQL. Для ЭКГ №9 разница с локальной моделью была менее `1.6e-15`. Проверены оба пути миграции: прежняя `4ffc` с `NOT NULL` и отдельная заполненная `0001`; исходные анонимные записи сохранились. Сценарии сохранности данных доступны в [тестах сервиса](../tests/test_service_auth.py) и [миграций](../tests/test_legacy_migration.py), общие команды проверок описаны в [CI](../.github/workflows/ci.yml).

## Вклад и сдача

| Участник | Исходный PR | Часть ЧП4 |
|---|---|---|
| Мария Павленко | [#6](https://github.com/Icemist/hse-ai-2026-ecg-ptbxl/pull/6) | Подключение сохранённой LR, `/forward`, `/info`, схемы запросов и ответов, Swagger |
| Ульяна Шелегова | [#14](https://github.com/Icemist/hse-ai-2026-ecg-ptbxl/pull/14) | SQLAlchemy, история, фильтры, пагинация и Alembic |
| Ирина Ахмадулина | [#17](https://github.com/Icemist/hse-ai-2026-ecg-ptbxl/pull/17) | Регистрация, JWT, личная история и защищённое удаление |
| Алексей Воронов | [#15](https://github.com/Icemist/hse-ai-2026-ecg-ptbxl/pull/15) | Compose, запуск без root, `.dockerignore`, `/health`, `/stats`, mypy и общие проверки |

Поздние интеграционные доработки Алексея находятся в [#19](https://github.com/Icemist/hse-ai-2026-ecg-ptbxl/pull/19): стабильные проверки истории, разделение схем и маршрутов, проверка наличия `sub`/`exp` в JWT, нормализация входа, схемы ошибок, сохранение старой истории и обновление инструкции.

Для команды BASE ссылка на общий PR прикрепляется каждым участником в `peer-reviewer.pro`. Общий PR содержит состав команды и вклад участников. Статус ревью материалов командой: ожидается.
