"""Бизнес-логика диалога с пользователем.

Связывает историю переписки в базе данных с агентом Haystack: загружает
последние сообщения, передаёт их агенту вместе с новым вопросом и сохраняет
результат. О Telegram не знает ничего.
"""

from __future__ import annotations

import logging

from haystack.dataclasses import ChatMessage as HaystackMessage

from app.config import LLMModel, Settings
from app.database.repository import MessageRepository, UserRepository
from app.models import ChatMessage, Role
from app.pipelines.factory import KnowledgeCore

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    """Некорректный ввод пользователя с готовым пояснением для ответа."""


class DialogError(Exception):
    """Сбой при получении ответа от агента с текстом для показа пользователю."""


class DialogService:
    """Отвечает на вопросы пользователя с учётом истории диалога и базы знаний."""

    def __init__(
        self,
        settings: Settings,
        user_repository: UserRepository,
        message_repository: MessageRepository,
        core: KnowledgeCore,
    ) -> None:
        """
        :param settings: Настройки приложения.
        :param user_repository: Репозиторий настроек пользователей.
        :param message_repository: Репозиторий истории сообщений.
        :param core: Ядро приложения с агентами по моделям.
        """
        self._settings = settings
        self._users = user_repository
        self._messages = message_repository
        self._core = core

    async def get_current_model(self, telegram_id: int) -> LLMModel:
        """Возвращает модель, выбранную пользователем.

        Если сохранённая модель была удалена из конфигурации, пользователь
        автоматически переводится на модель по умолчанию.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: Описание активной модели.
        """
        profile = await self._users.get_or_create(telegram_id, self._settings.default_model_id)
        model = self._settings.find_model(profile.model_id)

        if model is None:
            logger.warning(
                "Модель %s больше не указана в конфигурации, пользователь %s переведён на %s",
                profile.model_id, telegram_id, self._settings.default_model_id,
            )
            await self._users.set_model(telegram_id, self._settings.default_model_id)
            model = self._settings.find_model(self._settings.default_model_id)

        assert model is not None  # Гарантировано валидацией конфигурации при запуске.
        return model

    async def select_model(self, telegram_id: int, model_id: str) -> LLMModel:
        """Переключает пользователя на другую модель из конфигурации.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param model_id: Идентификатор выбранной модели.
        :return: Описание выбранной модели.
        :raises ValidationError: Если такой модели нет в конфигурации.
        """
        model = self._settings.find_model(model_id)
        if model is None:
            raise ValidationError("Эта модель больше недоступна. Выберите другую из списка.")

        await self._users.get_or_create(telegram_id, self._settings.default_model_id)
        await self._users.set_model(telegram_id, model_id)
        return model

    async def handle_question(self, telegram_id: int, question: str) -> str:
        """Отвечает на вопрос пользователя с учётом истории диалога.

        Агент сам решает, обращаться ли к базе знаний: на реплики, не требующие
        документов, лишний поиск не тратится.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :param question: Текст вопроса пользователя.
        :return: Текст ответа агента.
        :raises ValidationError: Если вопрос пустой или слишком длинный.
        :raises DialogError: Если агент не смог получить ответ.
        """
        question = question.strip()
        if not question:
            raise ValidationError("Сообщение пустое. Напишите вопрос текстом.")
        if len(question) > self._settings.max_user_message_length:
            raise ValidationError(
                f"Сообщение слишком длинное: {len(question)} символов. "
                f"Максимум — {self._settings.max_user_message_length}."
            )

        model = await self.get_current_model(telegram_id)
        history = await self._messages.get_recent(telegram_id, self._settings.max_history_messages)
        dialog = [_to_haystack(message) for message in history]
        dialog.append(HaystackMessage.from_user(question))

        agent = self._core.agent_for(model.model_id)
        try:
            result = await agent.run_async(messages=dialog)
        except Exception as error:
            logger.exception("Агент не смог ответить пользователю %s", telegram_id)
            raise DialogError(
                "Не удалось получить ответ. Проверьте подключение к сети и повторите запрос."
            ) from error

        answer = (result["last_message"].text or "").strip()
        if not answer:
            raise DialogError("Модель вернула пустой ответ. Попробуйте переформулировать вопрос.")

        logger.info(
            "Ответ пользователю %s: модель %s, сообщений в контексте %s, шагов %s, "
            "обращения к инструментам %s",
            telegram_id, model.model_id, len(dialog),
            result.get("step_count"), result.get("tool_call_counts") or "не потребовались",
        )

        # Вопрос сохраняем только вместе с ответом: иначе в истории осталась бы
        # реплика пользователя без ответа и следующий запрос ушёл бы с «дырой».
        await self._messages.add(telegram_id, Role.USER, question)
        await self._messages.add(telegram_id, Role.ASSISTANT, answer)
        return answer

    async def clear_history(self, telegram_id: int) -> int:
        """Удаляет всю сохранённую историю диалога пользователя.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: Количество удалённых сообщений.
        """
        return await self._messages.clear(telegram_id)

    async def get_history_size(self, telegram_id: int) -> int:
        """Возвращает количество сообщений в истории пользователя.

        :param telegram_id: Идентификатор пользователя в Telegram.
        :return: Число сохранённых сообщений.
        """
        return await self._messages.count(telegram_id)

    @property
    def available_models(self) -> list[LLMModel]:
        """Список моделей, доступных для выбора пользователем."""
        return self._settings.models


def _to_haystack(message: ChatMessage) -> HaystackMessage:
    """Переводит сообщение из формата приложения в формат Haystack.

    :param message: Сообщение диалога из базы данных.
    :return: Сообщение в формате, понятном агенту.
    """
    if message.role is Role.ASSISTANT:
        return HaystackMessage.from_assistant(message.content)
    return HaystackMessage.from_user(message.content)
