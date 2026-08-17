"""Наполнение и очистка базы знаний из командной строки.

Наполнение: читает документы из папки, разбирает их через Docling, режет на
фрагменты, строит эмбеддинги и загружает в Pinecone, ведя реестр документов
(тот же, что использует меню бота). Повторный запуск переиндексирует документ
заново: прежние фрагменты удаляются перед записью новых.

Удаление: убирает из базы все фрагменты одного источника по его имени.

Примеры запуска:
    python scripts/ingest_knowledge.py                       # папка из KNOWLEDGE_DIR
    python scripts/ingest_knowledge.py path/to/docs          # произвольная папка
    python scripts/ingest_knowledge.py --url https://...     # веб-страница
    python scripts/ingest_knowledge.py --delete faq.pdf      # удалить источник
    python scripts/ingest_knowledge.py --list                # показать содержимое базы
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# Позволяет запускать скрипт напрямую, без установки пакета.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ConfigError, Settings, load_settings  # noqa: E402
from app.database.connection import Database  # noqa: E402
from app.database.repository import DocumentRepository  # noqa: E402
from app.ingestion.formats import SUPPORTED_EXTENSIONS, format_list  # noqa: E402
from app.logger import setup_logging  # noqa: E402
from app.pipelines.factory import build_core  # noqa: E402
from app.services.knowledge_admin_service import (  # noqa: E402
    KnowledgeAdminError,
    KnowledgeAdminService,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _service(settings: Settings):
    """Открывает базу данных, собирает ядро и отдаёт сервис управления базой знаний.

    :param settings: Настройки приложения.
    :yield: Готовый к работе сервис управления базой знаний.
    """
    database = Database(settings.database_path)
    await database.connect()
    documents = DocumentRepository(database)
    await documents.import_legacy_registry(settings.registry_path)

    core = build_core(settings, documents)
    try:
        yield KnowledgeAdminService(
            settings=settings,
            document_store=core.document_store,
            parsing_pipeline=core.parsing,
            writing_pipeline=core.writing,
            summary_pipeline=core.summary,
            documents=documents,
        )
    finally:
        await core.document_store.close_async()
        await database.close()


def _collect_files(directory: Path) -> list[Path]:
    """Находит в папке все поддерживаемые документы, включая вложенные папки.

    :param directory: Папка с исходными документами.
    :return: Отсортированный список путей к файлам.
    """
    files = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files)


async def _ingest_directory(directory: Path, settings: Settings) -> int:
    """Наполняет базу знаний документами из папки.

    :param directory: Папка с исходными документами.
    :param settings: Настройки приложения.
    :return: Код возврата: 0 — успех, 1 — ошибка.
    """
    files = _collect_files(directory)
    if not files:
        logger.warning("В папке %s не найдено файлов форматов %s", directory, format_list())
        return 0

    logger.info("Найдено документов для обработки: %s", len(files))
    processed = 0
    async with _service(settings) as service:
        for file_path in files:
            source = file_path.relative_to(directory).as_posix()
            try:
                record = await service.ingest_path(file_path, source)
                logger.info("Готово: %s (фрагментов %s)", source, record.chunks)
                processed += 1
            except KnowledgeAdminError as error:
                logger.warning("Пропуск документа %s: %s", source, error)
            except Exception:
                logger.exception("Не удалось обработать документ %s, пропускаем", source)

    logger.info("Наполнение завершено. Обработано документов: %s из %s", processed, len(files))
    return 0 if processed else 1


async def _ingest_url(url: str, settings: Settings) -> int:
    """Добавляет в базу знаний содержимое веб-страницы.

    :param url: Адрес страницы.
    :param settings: Настройки приложения.
    :return: Код возврата: 0 — успех, 1 — ошибка.
    """
    async with _service(settings) as service:
        try:
            record = await service.ingest_url(url)
        except KnowledgeAdminError as error:
            logger.error("Загрузка страницы прервана: %s", error)
            return 1
    logger.info("Страница добавлена: %s (фрагментов %s)", record.source, record.chunks)
    return 0


async def _delete(source: str, settings: Settings) -> int:
    """Удаляет источник из базы знаний по его имени.

    :param source: Имя документа или адрес страницы, как при загрузке.
    :param settings: Настройки приложения.
    :return: Код возврата: 0 — успех, 1 — источник не найден.
    """
    async with _service(settings) as service:
        documents = await service.list_documents()
        target = next((item for item in documents if item.source == source), None)
        if target is None:
            logger.error("Источник %s в базе знаний не найден", source)
            return 1
        await service.delete_document(target.doc_id)
    logger.info("Источник %s удалён из базы знаний", source)
    return 0


async def _list(settings: Settings) -> int:
    """Выводит список источников, загруженных в базу знаний.

    :param settings: Настройки приложения.
    :return: Код возврата 0.
    """
    async with _service(settings) as service:
        documents = await service.list_documents()

    if not documents:
        logger.info("База знаний пуста")
        return 0
    logger.info("Источников в базе знаний: %s", len(documents))
    for document in documents:
        kind = "страница" if document.is_url else "файл"
        logger.info("  %s (%s), фрагментов: %s", document.source, kind, document.chunks)
    return 0


def main() -> int:
    """Разбирает аргументы командной строки и выполняет выбранную операцию.

    :return: Код возврата процесса.
    """
    parser = argparse.ArgumentParser(
        description="Наполнение и очистка базы знаний Pinecone с помощью Docling."
    )
    parser.add_argument(
        "directory",
        nargs="?",
        default=None,
        help=f"Папка с документами ({format_list()}). По умолчанию — KNOWLEDGE_DIR из .env",
    )
    parser.add_argument(
        "--url",
        metavar="ССЫЛКА",
        default=None,
        help="Загрузить в базу знаний содержимое веб-страницы по ссылке",
    )
    parser.add_argument(
        "--delete",
        metavar="ИМЯ",
        default=None,
        help="Удалить из базы знаний источник по имени или ссылке (как при загрузке)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Показать список источников, загруженных в базу знаний",
    )
    args = parser.parse_args()

    try:
        settings = load_settings()
    except ConfigError as error:
        print(f"Ошибка конфигурации: {error}", file=sys.stderr)
        return 1

    setup_logging(settings.log_level)

    try:
        if args.list:
            return asyncio.run(_list(settings))

        if args.delete:
            logger.info("Удаление источника из базы знаний: %s", args.delete)
            return asyncio.run(_delete(args.delete, settings))

        if args.url:
            logger.info("Загрузка страницы в базу знаний: %s", args.url)
            return asyncio.run(_ingest_url(args.url, settings))

        directory = Path(args.directory).resolve() if args.directory else settings.knowledge_dir
        if not directory.is_dir():
            logger.error("Папка с документами не найдена: %s", directory)
            return 1
        logger.info("Старт наполнения базы знаний из папки: %s", directory)
        return asyncio.run(_ingest_directory(directory, settings))
    except KeyboardInterrupt:
        logger.info("Операция прервана пользователем")
        return 1


if __name__ == "__main__":
    sys.exit(main())
