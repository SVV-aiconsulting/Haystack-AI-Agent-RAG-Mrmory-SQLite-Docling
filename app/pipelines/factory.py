"""Сборка ядра приложения: хранилища, пайплайнов и агентов.

Единственное место, где компоненты Haystack соединяются в рабочую систему.
И бот, и скрипт наполнения базы знаний собирают ядро отсюда, поэтому настройки
применяются одинаково и не расходятся между точками входа.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from haystack import Pipeline
from haystack.components.agents import Agent
from haystack.utils import Secret

from app.config import Settings
from app.database.repository import DocumentRepository
from app.pipelines.agent import build_agent
from app.pipelines.document_store import ProxyPineconeDocumentStore
from app.pipelines.indexing import build_parsing_pipeline, build_writing_pipeline
from app.pipelines.retrieval import build_retrieval_pipeline
from app.pipelines.summary import build_summary_pipeline
from app.pipelines.tools import build_document_tools, build_search_tool

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KnowledgeCore:
    """Собранное ядро: всё, что нужно сервисам для работы с базой знаний.

    :param document_store: Хранилище векторов Pinecone.
    :param parsing: Пайплайн разбора документа на фрагменты (нагружает процессор).
    :param writing: Пайплайн эмбеддингов и записи в базу (работает с сетью).
    :param summary: Пайплайн краткого резюме документа.
    :param agents: Агенты по идентификатору модели LLM.
    """

    document_store: ProxyPineconeDocumentStore
    parsing: Pipeline
    writing: Pipeline
    summary: Pipeline
    agents: dict[str, Agent]

    def agent_for(self, model_id: str) -> Agent:
        """Возвращает агента для выбранной пользователем модели.

        :param model_id: Идентификатор модели.
        :return: Агент этой модели или агент модели по умолчанию, если такой нет.
        """
        if model_id in self.agents:
            return self.agents[model_id]
        fallback_id = next(iter(self.agents))
        logger.warning(
            "Агент для модели %s не собран, используется %s", model_id, fallback_id
        )
        return self.agents[fallback_id]


def build_document_store(settings: Settings) -> ProxyPineconeDocumentStore:
    """Создаёт хранилище векторов Pinecone.

    :param settings: Настройки приложения.
    :return: Хранилище, готовое к записи и поиску.
    """
    return ProxyPineconeDocumentStore(
        api_key=Secret.from_token(settings.pinecone_api_key),
        index=settings.pinecone_index,
        namespace=settings.pinecone_namespace or "default",
        dimension=settings.embedding_dimensions,
        metric="cosine",
        proxy_url=settings.pinecone_proxy,
    )


def build_core(settings: Settings, documents: DocumentRepository) -> KnowledgeCore:
    """Собирает ядро приложения из настроек.

    :param settings: Настройки приложения.
    :param documents: Репозиторий реестра документов — нужен инструментам агента.
    :return: Готовое ядро.
    """
    document_store = build_document_store(settings)

    retrieval = build_retrieval_pipeline(settings, document_store)
    tools = [build_search_tool(retrieval), *build_document_tools(documents)]

    # Агент на каждую модель: генератор получает модель при создании,
    # и в момент запроса её уже не поменять.
    agents = {
        model.model_id: build_agent(settings, model.model_id, tools)
        for model in settings.models
    }

    core = KnowledgeCore(
        document_store=document_store,
        parsing=build_parsing_pipeline(settings),
        writing=build_writing_pipeline(settings, document_store),
        # Резюме строит модель по умолчанию: результат не должен зависеть
        # от того, какую модель выбрал загрузивший файл пользователь.
        summary=build_summary_pipeline(settings, settings.default_model_id),
        agents=agents,
    )
    logger.info("Ядро приложения собрано, агентов: %s", len(agents))
    return core
