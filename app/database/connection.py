"""Подключение к базе данных SQLite и создание схемы.

Модуль инкапсулирует работу с соединением, чтобы репозитории не знали
о деталях подключения и путях к файлу базы.
"""

from __future__ import annotations

import logging
from pathlib import Path

import aiosqlite

logger = logging.getLogger(__name__)

# Схема базы: настройки пользователей, история сообщений и реестр документов.
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    telegram_id INTEGER PRIMARY KEY,
    model_id    TEXT    NOT NULL,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    telegram_id INTEGER NOT NULL,
    role        TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT    NOT NULL,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (telegram_id) REFERENCES users (telegram_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_user ON messages (telegram_id, id);

CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT    PRIMARY KEY,
    source      TEXT    NOT NULL UNIQUE,
    kind        TEXT    NOT NULL CHECK (kind IN ('file', 'url')),
    chunks      INTEGER NOT NULL,
    size_bytes  INTEGER NOT NULL,
    summary     TEXT    NOT NULL DEFAULT '',
    uploaded_at TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""


class Database:
    """Управляет единственным соединением с SQLite на всё время работы бота."""

    def __init__(self, database_path: Path) -> None:
        """
        :param database_path: Путь к файлу базы данных SQLite.
        """
        self._database_path = database_path
        self._connection: aiosqlite.Connection | None = None

    @property
    def connection(self) -> aiosqlite.Connection:
        """Активное соединение с базой данных.

        :return: Открытое соединение.
        :raises RuntimeError: Если соединение ещё не установлено методом :meth:`connect`.
        """
        if self._connection is None:
            raise RuntimeError("Соединение с базой данных не установлено. Вызовите connect().")
        return self._connection

    async def connect(self) -> None:
        """Открывает соединение, включает внешние ключи и создаёт таблицы."""
        self._database_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = await aiosqlite.connect(self._database_path)
        self._connection.row_factory = aiosqlite.Row
        await self._connection.execute("PRAGMA foreign_keys = ON")
        await self._connection.executescript(SCHEMA_SQL)
        await self._connection.commit()
        logger.info("База данных подключена, схема проверена: %s", self._database_path)

    async def close(self) -> None:
        """Закрывает соединение с базой данных, если оно было открыто."""
        if self._connection is not None:
            await self._connection.close()
            self._connection = None
            logger.info("Соединение с базой данных закрыто")
