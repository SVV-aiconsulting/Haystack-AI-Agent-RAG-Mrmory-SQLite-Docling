"""Пайплайн краткого резюме загруженного документа.

Сразу после того как документ разобран и записан в базу знаний, бот показывает
пользователю, о чём этот документ. Резюме строится по началу документа — этого
достаточно, чтобы понять тему и структуру, и не требует повторного разбора файла.
"""

from __future__ import annotations

import logging

from haystack import Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

from app.config import Settings

logger = logging.getLogger(__name__)

# Шаблон запроса к модели. Двойные фигурные скобки Haystack подставляет из
# переменных, переданных в пайплайн при запуске.
_SUMMARY_TEMPLATE = """Ниже приведено начало документа «{{ source }}».

Составь краткое резюме на русском языке по такому плану:
1. Одно предложение о том, что это за документ и для кого он.
2. От трёх до пяти пунктов списком — ключевые темы и разделы.
3. Одно предложение о том, какие вопросы по этому документу стоит задавать.

Пиши только по содержанию документа, ничего не додумывай. Уложись в 150 слов.

Текст документа:
{{ content }}"""


def build_summary_pipeline(settings: Settings, model_id: str) -> Pipeline:
    """Собирает пайплайн построения резюме документа.

    Схема: ``текст документа → шаблон запроса → ответ модели``.

    :param settings: Настройки приложения.
    :param model_id: Идентификатор модели, которой поручено резюме.
    :return: Пайплайн с входами ``prompt_builder.source`` и ``prompt_builder.content``
        и выходом ``generator.replies``.
    """
    pipeline = Pipeline()
    pipeline.add_component(
        "prompt_builder",
        ChatPromptBuilder(
            template=[ChatMessage.from_user(_SUMMARY_TEMPLATE)],
            required_variables=["source", "content"],
        ),
    )
    pipeline.add_component(
        "generator",
        OpenAIChatGenerator(
            api_key=Secret.from_token(settings.openai_api_key),
            model=model_id,
            api_base_url=settings.openai_base_url,
            timeout=settings.request_timeout,
            http_client_kwargs=settings.openai_http_client_kwargs,
        ),
    )
    pipeline.connect("prompt_builder.prompt", "generator.messages")

    logger.info("Пайплайн резюме собран, модель: %s", model_id)
    return pipeline
