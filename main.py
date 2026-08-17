"""Точка входа приложения.

Собирает зависимости (конфигурация, база данных, ядро Haystack, бот), проверяет
доступность внешних сервисов и запускает получение сообщений Telegram.
"""

from __future__ import annotations

# Мгновенная обратная связь до тяжёлых импортов: torch, Docling и Haystack
# загружаются около 15 секунд, и без этой строки терминал всё это время молчит,
# из-за чего запуск выглядит зависшим. Логирование к этому моменту ещё не настроено.
print("⏳ Запуск бота: загрузка библиотек, это займёт 10–20 секунд…", flush=True)

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import TelegramNetworkError, TelegramUnauthorizedError
from aiogram.utils.token import TokenValidationError

from app.bot.handlers import router
from app.config import ConfigError, Settings, load_settings
from app.database.connection import Database
from app.database.repository import DocumentRepository, MessageRepository, UserRepository
from app.logger import setup_logging
from app.network import check_connectivity
from app.pipelines.factory import build_core
from app.services.dialog_service import DialogService
from app.services.knowledge_admin_service import KnowledgeAdminService

logger = logging.getLogger(__name__)


def create_bot(settings: Settings) -> Bot:
    """Создаёт объект бота, при необходимости настраивая работу через прокси.

    :param settings: Настройки приложения.
    :return: Готовый к работе объект бота.
    """
    session = AiohttpSession(proxy=settings.telegram_proxy) if settings.telegram_proxy else None
    if settings.telegram_proxy:
        logger.info("Telegram будет работать через прокси")
    else:
        logger.info("Telegram будет работать напрямую, без прокси")
    return Bot(token=settings.telegram_token, session=session)


async def run_bot(settings: Settings) -> None:
    """Запускает бота и корректно освобождает ресурсы при остановке.

    :param settings: Настройки приложения.
    """
    # Бот создаётся первым: некорректный токен обнаружится до открытия базы и сети.
    bot = create_bot(settings)

    database = Database(settings.database_path)
    await database.connect()

    documents = DocumentRepository(database)
    # Разовый перенос реестра из JSON, оставшегося от прежней версии приложения.
    await documents.import_legacy_registry(settings.registry_path)

    core = build_core(settings, documents)
    admin_service = KnowledgeAdminService(
        settings=settings,
        document_store=core.document_store,
        parsing_pipeline=core.parsing,
        writing_pipeline=core.writing,
        summary_pipeline=core.summary,
        documents=documents,
    )
    dialog_service = DialogService(
        settings=settings,
        user_repository=UserRepository(database),
        message_repository=MessageRepository(database),
        core=core,
    )

    await check_connectivity(
        telegram_proxy=settings.telegram_proxy,
        openai_proxy=settings.openai_proxy,
        openai_base_url=settings.openai_base_url,
        pinecone_proxy=settings.pinecone_proxy,
    )
    # База знаний не критична для чата: при сбое бот продолжит работать без неё.
    try:
        total = await core.document_store.count_documents_async()
        logger.info("База знаний доступна, фрагментов в индексе: %s", total)
    except Exception as error:
        logger.warning("База знаний недоступна при старте, бот ответит без неё: %s", error)

    dispatcher = Dispatcher()
    # Сервисы и настройки попадают в хендлеры как одноимённые аргументы.
    dispatcher["dialog_service"] = dialog_service
    dispatcher["admin_service"] = admin_service
    dispatcher["settings"] = settings
    dispatcher.include_router(router)

    try:
        bot_info = await bot.get_me()
        logger.info("Бот @%s запущен, доступные модели: %s",
                    bot_info.username, ", ".join(model.model_id for model in settings.models))
        await dispatcher.start_polling(bot)
    finally:
        await bot.session.close()
        await core.document_store.close_async()
        await database.close()
        logger.info("Бот остановлен, ресурсы освобождены")


def main() -> int:
    """Загружает настройки и запускает приложение.

    :return: Код возврата процесса: 0 — штатное завершение, 1 — ошибка запуска.
    """
    try:
        settings = load_settings()
    except ConfigError as error:
        print(f"Ошибка конфигурации: {error}", file=sys.stderr)
        return 1

    setup_logging(settings.log_level)

    try:
        asyncio.run(run_bot(settings))
    except KeyboardInterrupt:
        logger.info("Получен сигнал остановки от пользователя")
    except TokenValidationError:
        logger.error(
            "Токен бота имеет неверный формат. Проверьте параметр TELEGRAM_BOT_TOKEN "
            "в файле .env — он должен выглядеть как 123456789:AA... и быть получен у @BotFather"
        )
        return 1
    except TelegramUnauthorizedError:
        logger.error(
            "Telegram отклонил токен бота. Убедитесь, что TELEGRAM_BOT_TOKEN в файле .env "
            "актуален и бот не был удалён в @BotFather"
        )
        return 1
    except TelegramNetworkError:
        logger.error(
            "Не удалось связаться с Telegram. Проверьте параметр TELEGRAM_PROXY_URL в файле .env "
            "и выполните диагностику: python scripts/check_network.py"
        )
        return 1
    except Exception:
        logger.exception("Критическая ошибка, работа бота прервана")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
