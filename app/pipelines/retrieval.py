"""Пайплайн поиска по базе знаний.

Превращает вопрос в вектор, находит ближайшие фрагменты в Pinecone и оформляет
их в текст со ссылками на источники. Этот же пайплайн оборачивается в инструмент
агента: агент сам решает, когда обратиться к базе знаний.
"""

from __future__ import annotations

import logging

from haystack import Pipeline
from haystack.components.embedders import OpenAITextEmbedder
from haystack.utils import Secret
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore

from app.config import Settings
from app.pipelines.components.context_builder import ContextBuilder

logger = logging.getLogger(__name__)


def build_retrieval_pipeline(
    settings: Settings, document_store: PineconeDocumentStore
) -> Pipeline:
    """Собирает пайплайн поиска по базе знаний.

    Схема: ``вопрос → эмбеддинг → поиск в Pinecone → текст контекста``.

    :param settings: Настройки приложения.
    :param document_store: Хранилище векторов Pinecone.
    :return: Готовый к запуску пайплайн с входом ``text_embedder.text``
        и выходом ``context_builder.context``.
    """
    pipeline = Pipeline()
    pipeline.add_component(
        "text_embedder",
        OpenAITextEmbedder(
            api_key=Secret.from_token(settings.openai_api_key),
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            api_base_url=settings.openai_base_url,
            timeout=settings.request_timeout,
            http_client_kwargs=settings.openai_http_client_kwargs,
        ),
    )
    pipeline.add_component(
        "retriever",
        PineconeEmbeddingRetriever(document_store=document_store, top_k=settings.rag_top_k),
    )
    pipeline.add_component(
        "context_builder", ContextBuilder(score_threshold=settings.rag_score_threshold)
    )

    pipeline.connect("text_embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever.documents", "context_builder.documents")

    logger.info(
        "Пайплайн поиска собран. Фрагментов на запрос: %s. Порог близости: %.2f",
        settings.rag_top_k,
        settings.rag_score_threshold,
    )
    return pipeline
