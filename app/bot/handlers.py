"""Обработчики сообщений и нажатий кнопок Telegram-бота.

Слой представления: разбирает события Telegram, вызывает сервисы и форматирует
ответ. Бизнес-логики здесь нет.
"""

from __future__ import annotations

import html
import logging
import re

from aiogram import F, Router
from aiogram.enums import ChatAction
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import CallbackQuery, Message

from app.bot import keyboards
from app.config import Settings
from app.ingestion.formats import format_list, is_supported
from app.models import DocumentRecord
from app.services.dialog_service import DialogError, DialogService, ValidationError
from app.services.knowledge_admin_service import KnowledgeAdminError, KnowledgeAdminService

logger = logging.getLogger(__name__)

router = Router(name="dialog")

# Telegram не принимает сообщения длиннее 4096 символов, оставляем запас.
TELEGRAM_MESSAGE_LIMIT = 4000

# Сообщение считается ссылкой на добавление в базу знаний, только если оно
# целиком состоит из одного адреса. Иначе вопрос «что написано на https://… ?»
# был бы понят как команда загрузки, а не как обращение к агенту.
_BARE_URL_PATTERN = re.compile(r"^https?://\S+$")

WELCOME_TEXT = (
    "👋 Привет! Я бот с памятью: помню весь наш диалог и учитываю его в ответах.\n\n"
    "Отправьте документ — я разберу его, покажу краткое резюме и дальше буду "
    "отвечать на вопросы по его содержанию.\n\n"
    "<b>Кнопки под полем ввода:</b>\n"
    "🤖 <b>Выбрать модель</b> — переключить модель LLM\n"
    "🧹 <b>Очистить диалог</b> — стереть всю историю переписки\n"
    "📚 <b>База знаний</b> — список источников; отправьте файл или ссылку, чтобы добавить\n"
    "ℹ️ <b>Статус</b> — текущая модель и размер истории"
)


def _escape(text: str) -> str:
    """Экранирует текст для безопасной вставки в сообщение с разметкой HTML.

    Имена файлов и адреса страниц приходят от пользователя и могут содержать
    символы ``&``, ``<`` и ``>``. Без экранирования Telegram отклонит сообщение.

    :param text: Исходный текст.
    :return: Текст, пригодный для вставки в HTML-разметку.
    """
    return html.escape(text, quote=False)


async def _send_long_answer(message: Message, text: str) -> None:
    """Отправляет текст пользователю, разбивая его на части при превышении лимита Telegram.

    :param message: Сообщение, в ответ на которое отправляется текст.
    :param text: Текст ответа любой длины.
    """
    for start in range(0, len(text), TELEGRAM_MESSAGE_LIMIT):
        await message.answer(text[start : start + TELEGRAM_MESSAGE_LIMIT])


@router.message(CommandStart())
async def handle_start(message: Message, dialog_service: DialogService) -> None:
    """Приветствует пользователя, регистрирует его и показывает главное меню.

    :param message: Входящее сообщение с командой /start.
    :param dialog_service: Сервис работы с диалогом.
    """
    await dialog_service.get_current_model(message.from_user.id)
    await message.answer(
        WELCOME_TEXT, parse_mode="HTML", reply_markup=keyboards.main_menu_keyboard()
    )


@router.message(Command("help"))
async def handle_help(message: Message) -> None:
    """Показывает справку по возможностям бота.

    :param message: Входящее сообщение с командой /help.
    """
    await message.answer(
        WELCOME_TEXT, parse_mode="HTML", reply_markup=keyboards.main_menu_keyboard()
    )


@router.message(Command("id"))
async def handle_id(message: Message) -> None:
    """Сообщает пользователю его Telegram ID (нужен для списка ADMIN_IDS).

    :param message: Входящее сообщение с командой /id.
    """
    await message.answer(
        f"Ваш Telegram ID: <code>{message.from_user.id}</code>\n"
        f"Впишите его в ADMIN_IDS файла .env, чтобы ограничить управление базой знаний.",
        parse_mode="HTML",
    )


@router.message(Command("model"))
@router.message(F.text == keyboards.BUTTON_SELECT_MODEL)
async def handle_select_model(message: Message, dialog_service: DialogService) -> None:
    """Показывает список доступных моделей с отметкой текущей.

    :param message: Входящее сообщение (команда /model или нажатие кнопки меню).
    :param dialog_service: Сервис работы с диалогом.
    """
    current_model = await dialog_service.get_current_model(message.from_user.id)
    await message.answer(
        f"Текущая модель: <b>{_escape(current_model.title)}</b>\n\nВыберите модель:",
        parse_mode="HTML",
        reply_markup=keyboards.models_keyboard(
            dialog_service.available_models, current_model.model_id
        ),
    )


@router.message(Command("clear"))
@router.message(F.text == keyboards.BUTTON_CLEAR_DIALOG)
async def handle_clear_request(message: Message, dialog_service: DialogService) -> None:
    """Запрашивает подтверждение перед удалением истории диалога.

    :param message: Входящее сообщение (команда /clear или нажатие кнопки меню).
    :param dialog_service: Сервис работы с диалогом.
    """
    history_size = await dialog_service.get_history_size(message.from_user.id)
    if history_size == 0:
        await message.answer("История уже пуста — удалять нечего.")
        return

    await message.answer(
        f"Удалить всю историю диалога? Сохранено сообщений: <b>{history_size}</b>.\n"
        f"Действие необратимо.",
        parse_mode="HTML",
        reply_markup=keyboards.clear_confirmation_keyboard(),
    )


@router.message(Command("status"))
@router.message(F.text == keyboards.BUTTON_STATUS)
async def handle_status(message: Message, dialog_service: DialogService) -> None:
    """Показывает выбранную модель и количество сообщений в истории.

    :param message: Входящее сообщение (команда /status или нажатие кнопки меню).
    :param dialog_service: Сервис работы с диалогом.
    """
    current_model = await dialog_service.get_current_model(message.from_user.id)
    history_size = await dialog_service.get_history_size(message.from_user.id)
    await message.answer(
        f"🤖 Модель: <b>{_escape(current_model.title)}</b>\n"
        f"💬 Сообщений в истории: <b>{history_size}</b>",
        parse_mode="HTML",
    )


def _format_knowledge_list(documents: list[DocumentRecord], can_manage: bool) -> str:
    """Формирует текст со списком источников базы знаний.

    :param documents: Записи об источниках.
    :param can_manage: Разрешено ли пользователю управлять базой (влияет на подсказку).
    :return: Готовый текст сообщения.
    """
    if not documents:
        text = "📚 База знаний пуста."
    else:
        lines = ["📚 <b>Источники в базе знаний:</b>", ""]
        for document in documents:
            icon = "🔗" if document.is_url else "📄"
            lines.append(f"{icon} {_escape(document.source)} — фрагментов {document.chunks}")
        text = "\n".join(lines)
    if can_manage:
        text += (
            f"\n\nОтправьте файл ({format_list()}) или ссылку, чтобы добавить источник.\n"
            f"Нажмите на источник ниже, чтобы удалить его."
        )
    return text


@router.message(Command("knowledge"))
@router.message(F.text == keyboards.BUTTON_KNOWLEDGE)
async def handle_knowledge(
    message: Message, admin_service: KnowledgeAdminService, settings: Settings
) -> None:
    """Показывает список источников базы знаний и кнопки удаления для админов.

    :param message: Входящее сообщение (команда /knowledge или нажатие кнопки меню).
    :param admin_service: Сервис управления базой знаний.
    :param settings: Настройки приложения (проверка прав на управление).
    """
    can_manage = settings.is_admin(message.from_user.id)
    documents = await admin_service.list_documents()
    keyboard = keyboards.knowledge_list_keyboard(documents) if can_manage and documents else None
    await message.answer(
        _format_knowledge_list(documents, can_manage),
        parse_mode="HTML",
        reply_markup=keyboard,
    )


@router.message(Command("delete"))
async def handle_delete_command(
    message: Message,
    command: CommandObject,
    admin_service: KnowledgeAdminService,
    settings: Settings,
) -> None:
    """Удаляет источник из базы знаний по имени: ``/delete имя_файла``.

    :param message: Входящее сообщение с командой /delete.
    :param command: Разобранная команда с аргументами.
    :param admin_service: Сервис управления базой знаний.
    :param settings: Настройки приложения (проверка прав на управление).
    """
    if not settings.is_admin(message.from_user.id):
        await message.answer("⛔ Управление базой знаний доступно только администраторам.")
        return

    source = (command.args or "").strip()
    if not source:
        await message.answer(
            "Укажите имя документа: <code>/delete имя_файла.pdf</code>", parse_mode="HTML"
        )
        return

    documents = await admin_service.list_documents()
    target = next((item for item in documents if item.source == source), None)
    if target is None:
        await message.answer(f"Документ «{_escape(source)}» не найден в базе знаний.",
                             parse_mode="HTML")
        return

    try:
        await admin_service.delete_document(target.doc_id)
    except Exception:
        logger.exception("Не удалось удалить источник %s", source)
        await message.answer("❌ Не удалось удалить документ. Попробуйте позже.")
        return
    await message.answer(f"🗑 Документ «{_escape(source)}» удалён из базы знаний.",
                         parse_mode="HTML")


@router.callback_query(F.data.startswith(keyboards.MODEL_CALLBACK_PREFIX))
async def handle_model_chosen(callback: CallbackQuery, dialog_service: DialogService) -> None:
    """Переключает пользователя на выбранную в списке модель.

    :param callback: Нажатие inline-кнопки с идентификатором модели.
    :param dialog_service: Сервис работы с диалогом.
    """
    model_id = callback.data.removeprefix(keyboards.MODEL_CALLBACK_PREFIX)

    try:
        model = await dialog_service.select_model(callback.from_user.id, model_id)
    except ValidationError as error:
        await callback.answer(str(error), show_alert=True)
        return

    await callback.message.edit_text(
        f"✅ Выбрана модель: <b>{_escape(model.title)}</b>\n\nИстория диалога сохранена.",
        parse_mode="HTML",
    )
    await callback.answer()


@router.callback_query(F.data == keyboards.CLEAR_CONFIRM)
async def handle_clear_confirmed(callback: CallbackQuery, dialog_service: DialogService) -> None:
    """Удаляет историю диалога после подтверждения пользователем.

    :param callback: Нажатие кнопки подтверждения.
    :param dialog_service: Сервис работы с диалогом.
    """
    deleted = await dialog_service.clear_history(callback.from_user.id)
    await callback.message.edit_text(
        f"🧹 История очищена, удалено сообщений: <b>{deleted}</b>.\n"
        f"Начинаем диалог с чистого листа.",
        parse_mode="HTML",
    )
    await callback.answer()


@router.callback_query(F.data == keyboards.CLEAR_CANCEL)
async def handle_clear_cancelled(callback: CallbackQuery) -> None:
    """Отменяет удаление истории диалога.

    :param callback: Нажатие кнопки отмены.
    """
    await callback.message.edit_text("Отменено, история сохранена.")
    await callback.answer()


@router.callback_query(F.data.startswith(keyboards.KB_DELETE_PREFIX))
async def handle_kb_delete_request(
    callback: CallbackQuery, admin_service: KnowledgeAdminService, settings: Settings
) -> None:
    """Запрашивает подтверждение удаления источника из базы знаний.

    :param callback: Нажатие кнопки источника в списке.
    :param admin_service: Сервис управления базой знаний.
    :param settings: Настройки приложения (проверка прав на управление).
    """
    if not settings.is_admin(callback.from_user.id):
        await callback.answer("Управление доступно только администраторам.", show_alert=True)
        return

    doc_id = callback.data.removeprefix(keyboards.KB_DELETE_PREFIX)
    document = await admin_service.find_by_doc_id(doc_id)
    if document is None:
        await callback.message.edit_text("Документ уже удалён или не найден.")
        await callback.answer()
        return

    await callback.message.edit_text(
        f"Удалить документ «{_escape(document.source)}» из базы знаний?\n"
        f"Фрагментов: <b>{document.chunks}</b>. Действие необратимо.",
        parse_mode="HTML",
        reply_markup=keyboards.knowledge_delete_confirmation_keyboard(doc_id),
    )
    await callback.answer()


@router.callback_query(F.data.startswith(keyboards.KB_DELETE_CONFIRM_PREFIX))
async def handle_kb_delete_confirmed(
    callback: CallbackQuery, admin_service: KnowledgeAdminService, settings: Settings
) -> None:
    """Удаляет источник из базы знаний после подтверждения.

    :param callback: Нажатие кнопки подтверждения.
    :param admin_service: Сервис управления базой знаний.
    :param settings: Настройки приложения (проверка прав на управление).
    """
    if not settings.is_admin(callback.from_user.id):
        await callback.answer("Управление доступно только администраторам.", show_alert=True)
        return

    doc_id = callback.data.removeprefix(keyboards.KB_DELETE_CONFIRM_PREFIX)
    document = await admin_service.find_by_doc_id(doc_id)
    if document is None:
        await callback.message.edit_text("Документ уже удалён или не найден.")
        await callback.answer()
        return

    try:
        await admin_service.delete_document(doc_id)
    except Exception:
        logger.exception("Не удалось удалить источник %s", document.source)
        await callback.message.edit_text("❌ Не удалось удалить документ. Попробуйте позже.")
        await callback.answer()
        return

    await callback.message.edit_text(
        f"🗑 Документ «{_escape(document.source)}» удалён из базы знаний.\n"
        f"Удалено фрагментов: <b>{document.chunks}</b>.",
        parse_mode="HTML",
    )
    await callback.answer()


@router.callback_query(F.data == keyboards.KB_DELETE_CANCEL)
async def handle_kb_delete_cancelled(callback: CallbackQuery) -> None:
    """Отменяет удаление источника из базы знаний.

    :param callback: Нажатие кнопки отмены.
    """
    await callback.message.edit_text("Удаление отменено, документ сохранён.")
    await callback.answer()


async def _report_added(message: Message, record: DocumentRecord) -> None:
    """Сообщает об успешной загрузке источника и показывает его резюме.

    :param message: Сообщение, в ответ на которое отправляется отчёт.
    :param record: Запись о загруженном источнике.
    """
    icon = "🔗" if record.is_url else "📄"
    await message.answer(
        f"✅ {icon} «{_escape(record.source)}» добавлен в базу знаний.\n"
        f"Фрагментов: <b>{record.chunks}</b>.",
        parse_mode="HTML",
    )
    if record.summary:
        await _send_long_answer(message, f"📝 Кратко о документе:\n\n{record.summary}")
    else:
        await message.answer(
            "Резюме составить не удалось, но документ загружен — задавайте вопросы по нему."
        )


@router.message(F.text.regexp(_BARE_URL_PATTERN))
async def handle_url(
    message: Message, admin_service: KnowledgeAdminService, settings: Settings
) -> None:
    """Добавляет в базу знаний содержимое веб-страницы по присланной ссылке.

    Срабатывает только на сообщение, состоящее из одной ссылки: ссылка внутри
    вопроса — это вопрос к агенту, а не команда загрузки.

    :param message: Входящее сообщение с одной ссылкой.
    :param admin_service: Сервис управления базой знаний.
    :param settings: Настройки приложения (проверка прав на управление).
    """
    if not settings.is_admin(message.from_user.id):
        await message.answer("⛔ Добавление страниц доступно только администраторам.")
        return

    await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
    try:
        record = await admin_service.ingest_url(message.text.strip())
    except KnowledgeAdminError as error:
        await message.answer(f"⚠️ {error}")
        return
    except Exception:
        logger.exception("Не удалось загрузить страницу для пользователя %s", message.from_user.id)
        await message.answer("❌ Не удалось добавить страницу. Попробуйте ещё раз позже.")
        return

    await _report_added(message, record)


@router.message(F.document)
async def handle_document(
    message: Message, admin_service: KnowledgeAdminService, settings: Settings
) -> None:
    """Добавляет присланный документ в базу знаний и показывает его резюме.

    :param message: Входящее сообщение с вложенным документом.
    :param admin_service: Сервис управления базой знаний.
    :param settings: Настройки приложения (проверка прав и лимита размера).
    """
    if not settings.is_admin(message.from_user.id):
        await message.answer("⛔ Загрузка документов доступна только администраторам.")
        return

    document = message.document
    filename = document.file_name or ""
    if not is_supported(filename):
        await message.answer(f"Поддерживаются только файлы: {format_list()}.")
        return

    limit_bytes = settings.max_document_size_mb * 1024 * 1024
    if document.file_size and document.file_size > limit_bytes:
        await message.answer(
            f"Файл слишком большой. Максимум — {settings.max_document_size_mb} МБ."
        )
        return

    await message.answer("⏳ Разбираю документ, это может занять до нескольких минут…")
    await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
    try:
        buffer = await message.bot.download(document)
        record = await admin_service.ingest_bytes(filename, buffer.read())
    except KnowledgeAdminError as error:
        await message.answer(f"⚠️ {error}")
        return
    except Exception:
        logger.exception("Не удалось загрузить документ от пользователя %s", message.from_user.id)
        await message.answer("❌ Не удалось добавить документ. Попробуйте ещё раз позже.")
        return

    await _report_added(message, record)


@router.message(F.photo)
async def handle_photo(
    message: Message, admin_service: KnowledgeAdminService, settings: Settings
) -> None:
    """Добавляет в базу знаний текст с присланной фотографии.

    Telegram передаёт снимок отдельным типом сообщения и в нескольких размерах —
    берём самый крупный, на нём распознавание точнее.

    :param message: Входящее сообщение с фотографией.
    :param admin_service: Сервис управления базой знаний.
    :param settings: Настройки приложения (проверка прав на управление).
    """
    if not settings.is_admin(message.from_user.id):
        await message.answer("⛔ Загрузка изображений доступна только администраторам.")
        return
    if not settings.docling_do_ocr:
        await message.answer(
            "Распознавание текста на изображениях выключено. "
            "Включите параметр DOCLING_DO_OCR в файле .env и перезапустите бота."
        )
        return

    photo = message.photo[-1]
    filename = f"photo_{photo.file_unique_id}.jpg"

    await message.answer("⏳ Распознаю текст на изображении…")
    await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)
    try:
        buffer = await message.bot.download(photo)
        record = await admin_service.ingest_bytes(filename, buffer.read())
    except KnowledgeAdminError as error:
        await message.answer(f"⚠️ {error}")
        return
    except Exception:
        logger.exception("Не удалось загрузить изображение от пользователя %s",
                         message.from_user.id)
        await message.answer("❌ Не удалось добавить изображение. Попробуйте ещё раз позже.")
        return

    await _report_added(message, record)


@router.message(F.text)
async def handle_question(message: Message, dialog_service: DialogService) -> None:
    """Отвечает на текстовый вопрос пользователя с учётом истории диалога.

    :param message: Входящее текстовое сообщение.
    :param dialog_service: Сервис работы с диалогом.
    """
    await message.bot.send_chat_action(chat_id=message.chat.id, action=ChatAction.TYPING)

    try:
        answer = await dialog_service.handle_question(message.from_user.id, message.text)
    except ValidationError as error:
        await message.answer(f"⚠️ {error}")
        return
    except DialogError as error:
        await message.answer(f"❌ {error}")
        return
    except Exception:
        logger.exception("Непредвиденная ошибка при обработке сообщения пользователя %s",
                         message.from_user.id)
        await message.answer("❌ Произошла внутренняя ошибка. Попробуйте повторить запрос позже.")
        return

    await _send_long_answer(message, answer)


@router.message()
async def handle_unsupported(message: Message) -> None:
    """Сообщает, что бот работает только с текстом и поддерживаемыми документами.

    :param message: Входящее сообщение неподдерживаемого типа (стикер, аудио и т. п.).
    """
    await message.answer(
        f"Я понимаю текстовые вопросы и документы для базы знаний: {format_list()}."
    )
