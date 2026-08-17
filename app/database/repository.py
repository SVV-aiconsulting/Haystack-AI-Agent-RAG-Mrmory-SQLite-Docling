"""Репозитории для доступа к данным пользователей, диалогов и документов.

Здесь собраны все SQL-запросы приложения: остальные слои работают
с базой только через методы этих классов.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from app.database.connection import Database
from app.models import ChatMessage, DocumentRecord, Role, UserProfile

logger = logging.getLogger(__name__)


class UserRepository:
    """Хранение и чтение настроек пользователей бота."""

    def __init__(self, database: Database) -> None:
        """
        :param database: Объект подключения к базе данных.
        """
        self._database = database

    async def get_or_create(self, telegram_id: int, default_model_id: str) -> UserProfile:
        """Возвращает профиль пользователя, создавая его при первом обращении.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param default_model_id: Модель, назначаемая новому пользователю.
        :return: Профиль пользователя с актуальной выбранной моделью.
        """
        connection = self._database.connection
        async with connection.execute(
            "SELECT telegram_id, model_id FROM users WHERE telegram_id = ?", (telegram_id,)
        ) as cursor:
            row = await cursor.fetchone()

        if row is not None:
            return UserProfile(telegram_id=row["telegram_id"], model_id=row["model_id"])

        await connection.execute(
            "INSERT INTO users (telegram_id, model_id) VALUES (?, ?)",
            (telegram_id, default_model_id),
        )
        await connection.commit()
        logger.info("Зарегистрирован новый пользователь %s, модель по умолчанию: %s",
                    telegram_id, default_model_id)
        return UserProfile(telegram_id=telegram_id, model_id=default_model_id)

    async def set_model(self, telegram_id: int, model_id: str) -> None:
        """Сохраняет выбранную пользователем модель.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param model_id: Идентификатор выбранной модели.
        """
        connection = self._database.connection
        await connection.execute(
            "UPDATE users SET model_id = ? WHERE telegram_id = ?", (model_id, telegram_id)
        )
        await connection.commit()
        logger.info("Пользователь %s переключился на модель %s", telegram_id, model_id)


class MessageRepository:
    """Хранение истории диалога каждого пользователя."""

    def __init__(self, database: Database) -> None:
        """
        :param database: Объект подключения к базе данных.
        """
        self._database = database

    async def add(self, telegram_id: int, role: Role, content: str) -> None:
        """Добавляет одно сообщение в историю пользователя.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param role: Роль автора сообщения.
        :param content: Текст сообщения.
        """
        connection = self._database.connection
        await connection.execute(
            "INSERT INTO messages (telegram_id, role, content) VALUES (?, ?, ?)",
            (telegram_id, role.value, content),
        )
        await connection.commit()

    async def get_recent(self, telegram_id: int, limit: int) -> list[ChatMessage]:
        """Возвращает последние сообщения диалога в хронологическом порядке.

        Выборка идёт от новых к старым, затем список разворачивается, чтобы
        LLM получила диалог в естественной последовательности.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param limit: Максимальное количество возвращаемых сообщений.
        :return: Список сообщений от самого раннего к самому позднему.
        """
        connection = self._database.connection
        async with connection.execute(
            "SELECT role, content FROM messages WHERE telegram_id = ? ORDER BY id DESC LIMIT ?",
            (telegram_id, limit),
        ) as cursor:
            rows = await cursor.fetchall()

        return [ChatMessage(role=Role(row["role"]), content=row["content"]) for row in reversed(rows)]

    async def count(self, telegram_id: int) -> int:
        """Считает количество сохранённых сообщений пользователя.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: Число сообщений в истории.
        """
        connection = self._database.connection
        async with connection.execute(
            "SELECT COUNT(*) AS total FROM messages WHERE telegram_id = ?", (telegram_id,)
        ) as cursor:
            row = await cursor.fetchone()
        return int(row["total"]) if row else 0

    async def clear(self, telegram_id: int) -> int:
        """Полностью удаляет историю диалога пользователя.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: Количество удалённых сообщений.
        """
        connection = self._database.connection
        cursor = await connection.execute(
            "DELETE FROM messages WHERE telegram_id = ?", (telegram_id,)
        )
        await connection.commit()
        deleted = cursor.rowcount
        logger.info("Очищена история пользователя %s, удалено сообщений: %s", telegram_id, deleted)
        return deleted


class DocumentRepository:
    """Реестр источников, загруженных в базу знаний.

    Хранит перечень документов с их резюме и числом фрагментов. Сами векторы
    лежат в Pinecone, здесь — только то, что нужно меню бота и инструментам агента.
    """

    def __init__(self, database: Database) -> None:
        """
        :param database: Объект подключения к базе данных.
        """
        self._database = database

    async def upsert(self, record: DocumentRecord) -> None:
        """Добавляет запись об источнике или обновляет её при повторной загрузке.

        :param record: Запись об источнике.
        """
        connection = self._database.connection
        await connection.execute(
            """
            INSERT INTO documents (doc_id, source, kind, chunks, size_bytes, summary)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (doc_id) DO UPDATE SET
                source      = excluded.source,
                kind        = excluded.kind,
                chunks      = excluded.chunks,
                size_bytes  = excluded.size_bytes,
                summary     = excluded.summary,
                uploaded_at = datetime('now')
            """,
            (
                record.doc_id,
                record.source,
                record.kind,
                record.chunks,
                record.size_bytes,
                record.summary,
            ),
        )
        await connection.commit()

    async def list_all(self) -> list[DocumentRecord]:
        """Возвращает все источники базы знаний, отсортированные по имени.

        Сортировка выполняется в Python: встроенная в SQLite сортировка без учёта
        регистра работает только с латиницей, и русские имена файлов оказались бы
        в списке вперемешку.

        :return: Список записей об источниках.
        """
        connection = self._database.connection
        async with connection.execute("SELECT * FROM documents") as cursor:
            rows = await cursor.fetchall()
        records = [_row_to_document(row) for row in rows]
        return sorted(records, key=lambda record: record.source.casefold())

    async def get_by_doc_id(self, doc_id: str) -> DocumentRecord | None:
        """Находит источник по идентификатору (используется кнопками меню).

        :param doc_id: Идентификатор источника.
        :return: Запись или ``None``, если источника нет в реестре.
        """
        return await self._find("doc_id", doc_id)

    async def get_by_source(self, source: str) -> DocumentRecord | None:
        """Находит источник по имени файла или адресу страницы.

        :param source: Имя документа или URL.
        :return: Запись или ``None``, если источника нет в реестре.
        """
        return await self._find("source", source)

    async def delete(self, doc_id: str) -> None:
        """Удаляет запись об источнике из реестра.

        :param doc_id: Идентификатор источника.
        """
        connection = self._database.connection
        await connection.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        await connection.commit()

    async def import_legacy_registry(self, registry_path: Path) -> int:
        """Переносит записи из устаревшего JSON-реестра в базу данных.

        Выполняется один раз при запуске: после успешного переноса файл
        переименовывается, чтобы перенос не повторялся. Записи, уже имеющиеся
        в базе, не затрагиваются — свежие данные важнее архивных.

        :param registry_path: Путь к файлу ``knowledge_registry.json``.
        :return: Количество перенесённых записей.
        """
        if not registry_path.exists():
            return 0

        try:
            raw = json.loads(registry_path.read_text(encoding="utf-8"))
            legacy_documents = raw.get("documents", [])
        except (OSError, json.JSONDecodeError):
            logger.exception("Не удалось прочитать устаревший реестр документов, перенос пропущен")
            return 0

        connection = self._database.connection
        imported = 0
        for item in legacy_documents:
            try:
                await connection.execute(
                    """
                    INSERT OR IGNORE INTO documents
                        (doc_id, source, kind, chunks, size_bytes, summary, uploaded_at)
                    VALUES (?, ?, ?, ?, ?, '', ?)
                    """,
                    (
                        item["doc_id"],
                        item["source"],
                        item.get("kind", "file"),
                        int(item.get("chunks", 0)),
                        int(item.get("size_bytes", 0)),
                        item.get("uploaded_at") or "",
                    ),
                )
                imported += 1
            except (KeyError, TypeError, ValueError):
                logger.warning("Пропущена некорректная запись устаревшего реестра: %r", item)
        await connection.commit()

        registry_path.replace(registry_path.with_suffix(".json.imported"))
        logger.info(
            "Реестр документов перенесён в базу данных, записей: %s. "
            "Старый файл сохранён с расширением .imported",
            imported,
        )
        return imported

    async def _find(self, column: str, value: str) -> DocumentRecord | None:
        """Возвращает источник по значению одной из уникальных колонок.

        :param column: Имя колонки: ``doc_id`` или ``source``.
        :param value: Искомое значение.
        :return: Запись или ``None``.
        """
        connection = self._database.connection
        async with connection.execute(
            f"SELECT * FROM documents WHERE {column} = ?", (value,)
        ) as cursor:
            row = await cursor.fetchone()
        return _row_to_document(row) if row else None


def _row_to_document(row) -> DocumentRecord:
    """Превращает строку таблицы ``documents`` в доменную модель.

    :param row: Строка результата запроса.
    :return: Запись об источнике.
    """
    return DocumentRecord(
        doc_id=row["doc_id"],
        source=row["source"],
        kind=row["kind"],
        chunks=row["chunks"],
        size_bytes=row["size_bytes"],
        summary=row["summary"],
        uploaded_at=row["uploaded_at"],
    )
