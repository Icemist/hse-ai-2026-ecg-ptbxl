"""Настройка подключения к базе данных: создание Engine, Session и зависимости FastAPI.

Адрес базы данных берётся из переменной окружения DATABASE_URL.
Благодаря этому один и тот же код можно использовать с SQLite при тестировании и с PostgreSQL при запуске через Docker Compose.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import Pool, StaticPool

DEFAULT_DATABASE_URL = "sqlite:///./data/history.db"


def database_url() -> str:
    """Получает адрес базы данных из переменной окружения DATABASE_URL.
    Если переменная не задана или пуста, используется адрес SQLite по умолчанию.
    """
    return (
        os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL).strip()
        or DEFAULT_DATABASE_URL
    )


def _enable_sqlite_foreign_keys(dbapi_connection: Any, _record: Any) -> None:
    """Включает проверку внешних ключей в SQLite.
    Без этой настройки SQLite не будет автоматически удалять связанные записи при использовании ON DELETE CASCADE.
    """
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def build_engine(url: str, *, poolclass: type[Pool] | None = None) -> Engine:
    """Создаёт Engine — объект для управления подключениями к базе данных.

    Дополнительно учитывает особенности SQLite:
    - разрешает использовать подключение из разных потоков;
    - для базы в оперативной памяти использует StaticPool;
    - автоматически создаёт папку для файла базы данных, если её нет.

    Параметр poolclass позволяет отдельно указать способ управления подключениями, например при запуске миграций Alembic.
    """
    parsed = make_url(url)
    backend = parsed.get_backend_name()
    kwargs: dict[str, Any] = {"pool_pre_ping": True}
    if backend == "sqlite":
        # FastAPI TestClient может выполнять запросы в другом потоке.
        # Эта настройка разрешает использовать подключение из разных потоков.
        kwargs["connect_args"] = {"check_same_thread": False}
        database = parsed.database or ""
        if database == ":memory:":
            # Если база хранится в оперативной памяти, используем одно
            # общее подключение, чтобы все запросы работали с одной базой.
            kwargs["poolclass"] = StaticPool
        elif database:
            # SQLAlchemy сама не создаёт папки для файла SQLite.
            # Поэтому заранее создаём родительскую папку, если её нет.
            Path(database).expanduser().parent.mkdir(parents=True, exist_ok=True)
    if poolclass is not None:
        kwargs["poolclass"] = poolclass
    engine = create_engine(url, **kwargs)
    if backend == "sqlite":
        # При каждом новом подключении включаем проверку внешних ключей.
        event.listen(engine, "connect", _enable_sqlite_foreign_keys)
    return engine


@lru_cache(maxsize=None)
def _engine_for(url: str) -> Engine:
    """
    Создаёт Engine для указанного адреса базы данных.
    Благодаря lru_cache уже созданный Engine сохраняется в кэше и повторно используется при обращении к тому же адресу.
    """
    return build_engine(url)


@lru_cache(maxsize=None)
def _sessionmaker_for(url: str) -> sessionmaker[Session]:
    """
    Создаёт фабрику Session для указанной базы данных.

    autoflush=False отключает автоматическую отправку изменений в БД
    перед выполнением некоторых запросов.

    expire_on_commit=False позволяет обращаться к атрибутам объекта
    после commit(), не загружая их повторно из базы данных.
    """
    return sessionmaker(bind=_engine_for(url), autoflush=False, expire_on_commit=False)


def get_engine() -> Engine:
    """Возвращает Engine для текущей базы данных."""
    return _engine_for(database_url())


def get_sessionmaker() -> sessionmaker[Session]:
    """Возвращает фабрику для создания сессий работы с базой данных."""
    return _sessionmaker_for(database_url())


def get_db() -> Iterator[Session]:
    """Создаёт сессию базы данных для одного HTTP-запроса FastAPI.

    yield передаёт сессию в endpoint.
    После завершения запроса блок finally закрывает сессию,
    даже если во время обработки возникла ошибка.
    """
    session = get_sessionmaker()()
    try:
        yield session
    finally:
        session.close()
