"""Хранилище векторов Pinecone с поддержкой прокси.

Штатный ``PineconeDocumentStore`` из Haystack создаёт клиента Pinecone сам и не
даёт настроить маршрут соединения. В сетях, где Pinecone доступен только через
прокси, это делает базу знаний неработоспособной.

Подкласс переопределяет два метода подключения к индексу и добавляет к ним две
вещи: адрес прокси и строгую проверку индекса. В отличие от штатной версии он
не создаёт индекс на лету, а требует уже существующий: молча созданный пустой
индекс с неверной размерностью — источник трудноуловимых ошибок поиска.
"""

from __future__ import annotations

import logging

from haystack_integrations.document_stores.pinecone import PineconeDocumentStore
from pinecone import Pinecone, PineconeAsyncio

logger = logging.getLogger(__name__)

# Метка источника запросов: Pinecone использует её в своей статистике.
_SOURCE_TAG = "haystack"


class PineconeConfigError(Exception):
    """Индекс Pinecone отсутствует или настроен не под используемую модель."""


class ProxyPineconeDocumentStore(PineconeDocumentStore):
    """``PineconeDocumentStore``, работающий через прокси и с проверкой индекса."""

    def __init__(self, *args, proxy_url: str = "", **kwargs) -> None:
        """
        :param args: Позиционные аргументы штатного хранилища.
        :param proxy_url: URL прокси. Пустая строка — прямое соединение.
        :param kwargs: Именованные аргументы штатного хранилища:
            ``api_key``, ``index``, ``namespace``, ``dimension``, ``metric``.
        """
        super().__init__(*args, **kwargs)
        self._proxy_url = proxy_url or None
        logger.info(
            "Хранилище Pinecone создано. Индекс: %s. Пространство имён: %s. Прокси: %s",
            self.index_name,
            self.namespace,
            proxy_url or "не используется",
        )

    def _initialize_index(self) -> None:
        """Подключается к индексу Pinecone синхронным клиентом.

        :raises PineconeConfigError: Если индекс не найден или его размерность
            не совпадает с моделью эмбеддингов.
        """
        if self._index is not None:
            return

        client = Pinecone(
            api_key=self.api_key.resolve_value(),
            source_tag=_SOURCE_TAG,
            proxy_url=self._proxy_url,
        )
        if self.index_name not in client.list_indexes().names():
            raise PineconeConfigError(_index_not_found_message(self.index_name))

        self._index = client.Index(name=self.index_name)
        stats = self._index.describe_index_stats()
        self._apply_dimension(stats.get("dimension"))

    async def _initialize_async_index(self) -> None:
        """Подключается к индексу Pinecone асинхронным клиентом.

        :raises PineconeConfigError: Если индекс не найден или его размерность
            не совпадает с моделью эмбеддингов.
        """
        if self._async_index is not None:
            return

        async_client = PineconeAsyncio(
            api_key=self.api_key.resolve_value(),
            source_tag=_SOURCE_TAG,
            proxy_url=self._proxy_url,
        )
        try:
            indexes = await async_client.list_indexes()
            host = next(
                (index["host"] for index in indexes if index["name"] == self.index_name), None
            )
            if host is None:
                raise PineconeConfigError(_index_not_found_message(self.index_name))

            self._async_index = async_client.IndexAsyncio(host=host)
            stats = await self._async_index.describe_index_stats()
            self._apply_dimension(stats.get("dimension"))
        finally:
            # Клиент нужен только для поиска хоста: дальше работа идёт через сам индекс.
            await async_client.close()

    def _apply_dimension(self, actual_dimension: int | None) -> None:
        """Сверяет размерность индекса с моделью эмбеддингов и запоминает её.

        :param actual_dimension: Размерность, сообщённая Pinecone.
        :raises PineconeConfigError: Если размерности не совпадают.
        """
        if actual_dimension and actual_dimension != self.dimension:
            raise PineconeConfigError(
                f"Размерность индекса Pinecone «{self.index_name}» — {actual_dimension}, "
                f"а модель эмбеддингов выдаёт {self.dimension}. Приведите параметр "
                f"EMBEDDING_DIMENSIONS в файле .env к размерности индекса или создайте "
                f"индекс нужной размерности."
            )
        self.dimension = actual_dimension or self.dimension
        # Служебный вектор нужен штатному хранилищу для выборки документов по фильтру.
        self._dummy_vector = [-10.0] * self.dimension


def _index_not_found_message(index_name: str) -> str:
    """Составляет пояснение к отсутствующему индексу.

    :param index_name: Имя индекса из настроек.
    :return: Текст ошибки с указанием, что делать дальше.
    """
    return (
        f"Индекс Pinecone «{index_name}» не найден. Проверьте параметр PINECONE_INDEX "
        f"в файле .env или создайте индекс в консоли Pinecone с метрикой cosine."
    )
