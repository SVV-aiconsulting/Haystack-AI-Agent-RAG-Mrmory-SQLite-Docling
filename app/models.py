"""Модели данных предметной области.

Простые структуры, которыми обмениваются слои приложения. Не зависят
ни от Telegram, ни от OpenAI, ни от способа хранения данных.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Role(StrEnum):
    """Роль автора сообщения в диалоге (совпадает с ролями OpenAI Chat API)."""

    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True)
class ChatMessage:
    """Одно сообщение диалога.

    :param role: Кто написал сообщение — пользователь или ассистент.
    :param content: Текст сообщения.
    """

    role: Role
    content: str

    def to_api_format(self) -> dict[str, str]:
        """Преобразует сообщение в формат, ожидаемый OpenAI Chat API.

        :return: Словарь вида ``{"role": ..., "content": ...}``.
        """
        return {"role": self.role.value, "content": self.content}


@dataclass(frozen=True)
class UserProfile:
    """Настройки пользователя бота.

    :param telegram_id: Идентификатор пользователя в Telegram.
    :param model_id: Идентификатор выбранной пользователем модели LLM.
    """

    telegram_id: int
    model_id: str


@dataclass(frozen=True)
class DocumentRecord:
    """Источник, загруженный в базу знаний: файл или веб-страница.

    :param doc_id: Короткий идентификатор источника, общий для всех его фрагментов.
    :param source: Имя файла или адрес страницы — то, что видит пользователь.
    :param kind: Тип источника: ``file`` (файл) или ``url`` (веб-страница).
    :param chunks: На сколько фрагментов разбит источник.
    :param size_bytes: Размер исходного файла или текста страницы в байтах.
    :param summary: Краткое резюме содержания, составленное моделью при загрузке.
    :param uploaded_at: Дата и время загрузки.
    """

    doc_id: str
    source: str
    kind: str
    chunks: int
    size_bytes: int
    summary: str = ""
    uploaded_at: str = ""

    @property
    def is_url(self) -> bool:
        """Является ли источник веб-страницей (а не файлом на диске)."""
        return self.kind == "url"
