"""Клавиатуры Telegram-бота.

Отвечает только за внешний вид кнопок и формат данных обратного вызова.
"""

from __future__ import annotations

from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)

from app.config import LLMModel
from app.models import DocumentRecord

# Префиксы callback_data позволяют различать нажатия разных inline-кнопок.
MODEL_CALLBACK_PREFIX = "model:"
CLEAR_CONFIRM = "clear:yes"
CLEAR_CANCEL = "clear:no"
# Управление базой знаний: показ подтверждения и само удаление по doc_id.
KB_DELETE_PREFIX = "kbdel:"
KB_DELETE_CONFIRM_PREFIX = "kbok:"
KB_DELETE_CANCEL = "kbno"

# Подписи кнопок постоянного меню — используются и при их обработке.
BUTTON_SELECT_MODEL = "🤖 Выбрать модель"
BUTTON_CLEAR_DIALOG = "🧹 Очистить диалог"
BUTTON_KNOWLEDGE = "📚 База знаний"
BUTTON_STATUS = "ℹ️ Статус"


def main_menu_keyboard() -> ReplyKeyboardMarkup:
    """Создаёт постоянное меню бота под полем ввода.

    :return: Клавиатура с кнопками выбора модели, очистки диалога, базы знаний и статуса.
    """
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text=BUTTON_SELECT_MODEL), KeyboardButton(text=BUTTON_CLEAR_DIALOG)],
            [KeyboardButton(text=BUTTON_KNOWLEDGE), KeyboardButton(text=BUTTON_STATUS)],
        ],
        resize_keyboard=True,
        input_field_placeholder="Напишите вопрос…",
    )


def models_keyboard(models: list[LLMModel], current_model_id: str) -> InlineKeyboardMarkup:
    """Создаёт список моделей для выбора, отмечая текущую галочкой.

    :param models: Доступные модели из конфигурации.
    :param current_model_id: Идентификатор выбранной сейчас модели.
    :return: Inline-клавиатура, по кнопке на модель.
    """
    rows = [
        [
            InlineKeyboardButton(
                text=f"{'✅ ' if model.model_id == current_model_id else ''}{model.title}",
                callback_data=f"{MODEL_CALLBACK_PREFIX}{model.model_id}",
            )
        ]
        for model in models
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


def clear_confirmation_keyboard() -> InlineKeyboardMarkup:
    """Создаёт клавиатуру подтверждения очистки истории.

    :return: Inline-клавиатура с кнопками подтверждения и отмены.
    """
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="🗑 Да, удалить", callback_data=CLEAR_CONFIRM),
                InlineKeyboardButton(text="Отмена", callback_data=CLEAR_CANCEL),
            ]
        ]
    )


# Максимальная длина подписи кнопки, чтобы длинные ссылки не ломали вид меню.
_BUTTON_LABEL_LIMIT = 45


def knowledge_list_keyboard(documents: list[DocumentRecord]) -> InlineKeyboardMarkup:
    """Создаёт список источников базы знаний с кнопкой удаления у каждого.

    :param documents: Записи об источниках из реестра.
    :return: Inline-клавиатура, по кнопке на источник (нажатие ведёт к удалению).
    """
    rows = []
    for document in documents:
        icon = "🔗" if document.is_url else "📄"
        label = document.source
        if len(label) > _BUTTON_LABEL_LIMIT:
            label = label[: _BUTTON_LABEL_LIMIT - 1] + "…"
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"🗑 {icon} {label}",
                    callback_data=f"{KB_DELETE_PREFIX}{document.doc_id}",
                )
            ]
        )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def knowledge_delete_confirmation_keyboard(doc_id: str) -> InlineKeyboardMarkup:
    """Создаёт клавиатуру подтверждения удаления документа из базы знаний.

    :param doc_id: Идентификатор удаляемого документа.
    :return: Inline-клавиатура с кнопками подтверждения и отмены.
    """
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="🗑 Да, удалить",
                    callback_data=f"{KB_DELETE_CONFIRM_PREFIX}{doc_id}",
                ),
                InlineKeyboardButton(text="Отмена", callback_data=KB_DELETE_CANCEL),
            ]
        ]
    )
