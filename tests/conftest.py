"""Общие настройки и вспомогательные объекты для тестов."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Позволяет запускать тесты без установки пакета: python -m pytest tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import LLMModel, Settings  # noqa: E402


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Настройки с заполненными обязательными полями для тестов.

    Ключи вымышленные: тесты не обращаются к внешним сервисам.

    :param tmp_path: Временная папка, выдаваемая pytest.
    :return: Объект настроек.
    """
    return Settings(
        telegram_token="123456789:AAtest",
        telegram_proxy="",
        openai_api_key="sk-test",
        openai_base_url="https://api.openai.com/v1",
        openai_proxy="",
        models=[LLMModel("gpt-4o-mini", "Быстрая"), LLMModel("gpt-4o", "Умная")],
        pinecone_api_key="pc-test",
        pinecone_index="test-index",
        database_path=tmp_path / "test.db",
        knowledge_dir=tmp_path / "knowledge",
        registry_path=tmp_path / "registry.json",
    )
