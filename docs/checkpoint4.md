# Чекпоинт 4. Запуск сервиса

Сервис использует логистическую регрессию из `notebooks/ML_baseline.ipynb`. На вход подаётся сигнал из 1000 отсчётов по 12 отведениям, частота 100 Гц, единицы mV. Порядок отведений: I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6. На выходе вероятности NORM, MI, STTC, CD и HYP, метки при пороге 0,5 и версия модели.

## Подготовка модели

```bash
uv sync --locked --extra service
uv run python scripts/download_checkpoint2.py
uv run jupyter lab
```

Выполните `notebooks/ML_baseline.ipynb` по порядку. Он обучает модель на тренировочных фолдах и сохраняет `models/baseline.pkl`. Если этот файл уже получен в ЧП3, можно использовать его. Сервис не запускает обучение.

## Docker Compose

Нужен работающий Docker с поддержкой Compose. Команды выполняются из корня репозитория.

```bash
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Впишите полученное значение в `JWT_SECRET` в `.env`. Выполните команду ещё раз и впишите новое значение в `POSTGRES_PASSWORD`. `token_urlsafe` даёт пароль, который можно передать в адрес подключения PostgreSQL без дополнительного кодирования. При другом пароле специальные символы в адресе подключения нужно кодировать.

`MODEL_FILE` указывает на файл модели на хосте. По умолчанию это `./models/baseline.pkl`. Файл должен существовать до запуска.

```bash
docker compose up --build -d --wait
docker compose ps
curl http://localhost:8000/health
```

PostgreSQL доступен контейнеру API по внутренней сети, порт БД на хост не публикуется. API доступен на `http://localhost:8000`, Swagger UI на `http://localhost:8000/docs`. Compose ждёт готовности PostgreSQL; затем API применяет миграции Alembic и загружает модель. Код приложения выполняется от пользователя с UID 10001.

Первый запуск рассчитан на новую БД. Если в БД уже есть анонимные предсказания из версии без JWT, текущая миграция добавления пользователей потребует доработки: она добавляет обязательный `user_id` без назначения владельца прежним записям. Том с такой историей сохраняйте до подготовки переноса.

Остановка с сохранением БД:

```bash
docker compose down
```

Логи запуска:

```bash
docker compose logs api
docker compose logs db
```

Dockerfile также сохраняет образ для разработки. Команда `docker build -t ecg-ptbxl .` собирает его с Jupyter и инструментами проверок, как описано в `setup.md`. Compose выбирает отдельный target `service`, которому PyTorch и Jupyter не требуются.

## Пример запросов

Ниже команды для Bash. В PowerShell используйте `curl.exe` и присвойте токен переменной `$TOKEN`.

Регистрация:

```bash
curl -X POST http://localhost:8000/register \
  -H 'Content-Type: application/json' \
  -d '{"email":"demo@example.com","password":"local-demo-password"}'
```

Получение токена (поле `username` содержит email):

```bash
curl -X POST http://localhost:8000/token \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  --data-urlencode 'username=demo@example.com' \
  --data-urlencode 'password=local-demo-password'
```

Скопируйте значение `access_token` из ответа:

```bash
TOKEN='вставьте access_token'
```

Подготовьте JSON с одной ЭКГ из тестового фолда локального PTB-XL и отправьте его модели:

```bash
uv run python scripts/export_api_example.py --output outputs/api_request.json
curl -X POST http://localhost:8000/forward \
  -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  --data-binary @outputs/api_request.json
```

Список полей ответа: `model_version`, `probabilities`, `labels`, `threshold`. Число отсчётов, отведений и частота проверяются при разборе запроса. Для неверного формата возвращается `422`, для запроса без действующего токена `401`.

Просмотр личной истории и фильтрация:

```bash
curl 'http://localhost:8000/history?limit=10&offset=0' \
  -H "Authorization: Bearer $TOKEN"
curl 'http://localhost:8000/history?label=MI&min_probability=0.7' \
  -H "Authorization: Bearer $TOKEN"
```

Ответ содержит `items`, `total`, `limit`, `offset`, `has_next`. Поддерживаются фильтры по версии модели, предсказанной метке, вероятности, начальной и конечной дате; `order=asc` меняет порядок сортировки. Пользователь видит только свои записи.

Статистика вызовов:

```bash
curl http://localhost:8000/stats
```

Статистика хранится в памяти процесса и сбрасывается при перезапуске API. История предсказаний хранится в PostgreSQL. API запускается с одним worker, чтобы статистика всех запросов собиралась в одном процессе. Время ответа включает обработку запроса сервисом; это не отдельный замер скорости модели.

В `/stats` возвращаются общее число вызовов, счётчики HTTP-кодов по маршрутам и p50/p95/p99 времени ответа в миллисекундах. Счётчики учитывают все вызовы с момента запуска; квантили считаются по последним 2048 измерениям. Запросы `/health` и `/stats` не учитываются.

Удаление личной истории:

```bash
curl -X DELETE http://localhost:8000/history \
  -H "Authorization: Bearer $TOKEN"
```

Этот запрос удаляет все предсказания текущего пользователя и связанные вероятности классов. Записи других пользователей сохраняются.

В Swagger UI сначала зарегистрируйтесь через `/register`, затем нажмите **Authorize**, введите email в поле username и пароль. После получения токена можно вызвать защищённые маршруты.

## Проверки

```bash
uv sync --locked --extra service
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -q
```

Тесты API используют временную БД и небольшую тестовую модель. Их результаты подтверждают работу приложения и форматов запросов; качество обученной модели оценивается отдельно в ЧП3.

Проверено 14.12.2026: 49 тестов прошли, Ruff и mypy для `service/` и `alembic/` завершились без ошибок. Docker Compose собрал и запустил API с PostgreSQL на чистой БД. Проверены UID 10001, миграции, авторизация, неверный сигнал, личная история и статистика запросов. Прогноз для `ecg_id=9` совпал с локальным вызовом модели. После пересоздания контейнеров история сохранилась, статистика процесса сбросилась.

## Вклад участников и сдача

| Участник | Работа |
|---|---|
| Мария Павленко | Подключение сохранённой модели, `/forward`, `/info`, схемы запросов и ответов, Swagger |
| Ульяна Шелегова | SQLAlchemy, сохранение предсказаний, фильтрация и пагинация истории, миграции Alembic |
| Ирина Ахмадулина | Регистрация, JWT, привязка истории к пользователю, защищённое удаление истории |
| Алексей Воронов | Docker Compose, запуск без root, `.dockerignore`, `/health`, `/stats`, mypy, общие проверки и инструкция запуска |

Для сдачи нужен общий PR с перечислением участников и их вклада. Каждый участник прикрепляет ссылку на него в системе своего курса. Перед сдачей команда проверяет запуск, примеры запросов и описание своей части. PR вливается без squash, чтобы сохранить авторство коммитов.
