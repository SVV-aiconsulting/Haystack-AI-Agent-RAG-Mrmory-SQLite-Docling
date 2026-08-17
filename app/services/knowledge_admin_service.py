"""Управление содержимым базы знаний: загрузка, резюме, удаление, список.

Сервис связывает пайплайны Haystack с реестром документов и ничего не знает о
Telegram. Тяжёлый разбор документа выполняется в отдельном потоке: Docling
нагружает процессор, и запускать его прямо в цикле событий нельзя — бот
перестал бы отвечать всем пользователям на время обработки файла.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from haystack import Document, Pipeline

from app.config import Settings
from app.database.repository import DocumentRepository
from app.ingestion.formats import format_list, is_supported
from app.ingestion.identity import document_id
from app.ingestion.web import WebFetchError, download_page, normalize_url
from app.models import DocumentRecord
from app.pipelines.document_store import ProxyPineconeDocumentStore

logger = logging.getLogger(__name__)


class KnowledgeAdminError(Exception):
    """Ошибка управления базой знаний с текстом, пригодным для показа пользователю."""


class KnowledgeAdminService:
    """Загружает, удаляет и перечисляет источники базы знаний."""

    def __init__(
        self,
        settings: Settings,
        document_store: ProxyPineconeDocumentStore,
        parsing_pipeline: Pipeline,
        writing_pipeline: Pipeline,
        summary_pipeline: Pipeline,
        documents: DocumentRepository,
    ) -> None:
        """
        :param settings: Настройки приложения.
        :param document_store: Хранилище векторов Pinecone.
        :param parsing_pipeline: Пайплайн разбора документа на фрагменты.
        :param writing_pipeline: Пайплайн эмбеддингов и записи в базу.
        :param summary_pipeline: Пайплайн краткого резюме документа.
        :param documents: Репозиторий реестра документов.
        """
        self._settings = settings
        self._document_store = document_store
        self._parsing = parsing_pipeline
        self._writing = writing_pipeline
        self._summary = summary_pipeline
        self._documents = documents
        self._max_document_size = settings.max_document_size_mb * 1024 * 1024
        # Разбор документа занимает процессор целиком, поэтому число одновременных
        # обработок ограничено: иначе несколько крупных файлов подряд «съедят» машину.
        self._parsing_slots = asyncio.Semaphore(settings.docling_max_concurrent)

    async def list_documents(self) -> list[DocumentRecord]:
        """Возвращает список источников базы знаний.

        :return: Записи об источниках, отсортированные по имени.
        """
        return await self._documents.list_all()

    async def find_by_doc_id(self, doc_id: str) -> DocumentRecord | None:
        """Находит источник по идентификатору (используется кнопками меню).

        :param doc_id: Идентификатор источника.
        :return: Запись или ``None``.
        """
        return await self._documents.get_by_doc_id(doc_id)

    async def ingest_bytes(self, filename: str, data: bytes) -> DocumentRecord:
        """Сохраняет присланный файл и добавляет его в базу знаний.

        :param filename: Имя файла (путь отбрасывается — берётся только имя).
        :param data: Содержимое файла.
        :return: Запись о загруженном документе с резюме.
        :raises KnowledgeAdminError: Если формат не поддерживается, файл слишком
            велик или не содержит извлекаемого текста.
        """
        # Берём только имя файла, отсекая любые пути — защита от подмены каталога.
        source = Path(filename).name
        if not is_supported(source):
            raise KnowledgeAdminError(
                f"Формат {Path(source).suffix or 'без расширения'} не поддерживается. "
                f"Допустимые: {format_list()}."
            )
        if len(data) > self._max_document_size:
            raise KnowledgeAdminError(
                f"Файл слишком большой. Максимум — {self._settings.max_document_size_mb} МБ."
            )

        self._settings.knowledge_dir.mkdir(parents=True, exist_ok=True)
        file_path = self._settings.knowledge_dir / source
        file_path.write_bytes(data)

        try:
            return await self._ingest(file_path, source=source, kind="file", size_bytes=len(data))
        except KnowledgeAdminError:
            # Нечитаемый файл не оставляем на диске: он только вводил бы в заблуждение.
            _safe_unlink(file_path)
            raise

    async def ingest_path(self, file_path: Path, source: str) -> DocumentRecord:
        """Добавляет в базу знаний документ, уже лежащий на диске.

        Используется скриптом наполнения базы из папки.

        :param file_path: Путь к файлу.
        :param source: Имя, под которым источник попадёт в базу знаний.
        :return: Запись о загруженном документе с резюме.
        :raises KnowledgeAdminError: Если формат не поддерживается или текста нет.
        """
        if not is_supported(file_path.name):
            raise KnowledgeAdminError(
                f"Формат {file_path.suffix or 'без расширения'} не поддерживается. "
                f"Допустимые: {format_list()}."
            )
        return await self._ingest(
            file_path, source=source, kind="file", size_bytes=file_path.stat().st_size
        )

    async def ingest_url(self, url: str) -> DocumentRecord:
        """Добавляет в базу знаний содержимое веб-страницы.

        Адрес страницы становится именем источника: по нему документ отображается
        в списке и удаляется, как обычный файл.

        :param url: Адрес страницы.
        :return: Запись о загруженном источнике с резюме.
        :raises KnowledgeAdminError: Если страница недоступна или не содержит текста.
        """
        try:
            source = normalize_url(url)
            temp_path, size_bytes = await download_page(
                url,
                self._settings.url_fetch_proxy,
                self._settings.request_timeout,
                self._max_document_size,
            )
        except WebFetchError as error:
            raise KnowledgeAdminError(str(error)) from error

        try:
            return await self._ingest(temp_path, source=source, kind="url", size_bytes=size_bytes)
        finally:
            temp_path.unlink(missing_ok=True)

    async def delete_document(self, doc_id: str) -> bool:
        """Удаляет источник из базы знаний: векторы, файл на диске и запись реестра.

        :param doc_id: Идентификатор источника.
        :return: ``True``, если источник был найден и удалён.
        """
        record = await self._documents.get_by_doc_id(doc_id)
        if record is None:
            return False

        await self._delete_vectors(doc_id)
        if not record.is_url:
            # Файл на диске есть только у файловых источников.
            try:
                (self._settings.knowledge_dir / record.source).unlink(missing_ok=True)
            except OSError:
                logger.warning("Не удалось удалить файл источника %s с диска", record.source)

        await self._documents.delete(doc_id)
        logger.info("Источник %s удалён из базы знаний", record.source)
        return True

    async def _ingest(
        self, file_path: Path, source: str, kind: str, size_bytes: int
    ) -> DocumentRecord:
        """Разбирает документ, записывает его в базу знаний и строит резюме.

        Прежняя версия источника удаляется до записи новой: так в базе не остаётся
        фрагментов, которых уже нет в документе.

        :param file_path: Путь к файлу на диске (для URL — временный файл).
        :param source: Имя источника.
        :param kind: Тип источника: ``file`` или ``url``.
        :param size_bytes: Размер исходного файла или страницы в байтах.
        :return: Запись об источнике.
        :raises KnowledgeAdminError: Если документ не содержит извлекаемого текста.
        """
        doc_id = document_id(source)
        await self._delete_vectors(doc_id)

        chunks = await self._parse(file_path, doc_id, source, kind)
        if not chunks:
            raise KnowledgeAdminError(
                "Не удалось извлечь текст из документа. Если это скан или фотография, "
                "включите распознавание текста параметром DOCLING_DO_OCR в файле .env."
            )

        written = await self._write(chunks, source)
        summary = await self._build_summary(source, chunks)
        record = DocumentRecord(
            doc_id=doc_id,
            source=source,
            kind=kind,
            chunks=written,
            size_bytes=size_bytes,
            summary=summary,
        )
        await self._documents.upsert(record)
        logger.info("Источник %s загружен в базу знаний, фрагментов: %s", source, written)
        return record

    async def _parse(
        self, file_path: Path, doc_id: str, source: str, kind: str
    ) -> list[Document]:
        """Разбирает документ на фрагменты в отдельном потоке.

        Docling занимает процессор на секунды и минуты. В цикле событий это
        остановило бы ответы всем пользователям сразу, поэтому разбор уходит
        в поток, а число одновременных разборов ограничено семафором.

        :param file_path: Путь к разбираемому файлу.
        :param doc_id: Идентификатор источника.
        :param source: Имя источника.
        :param kind: Тип источника.
        :return: Фрагменты документа с метаданными.
        :raises KnowledgeAdminError: Если Docling не смог разобрать документ.
        """
        inputs = {
            "converter": {"sources": [file_path]},
            "meta_enricher": {"doc_id": doc_id, "source": source, "kind": kind},
        }
        async with self._parsing_slots:
            logger.info("Начат разбор документа %s", source)
            try:
                result = await asyncio.to_thread(self._parsing.run, inputs)
            except Exception as error:
                logger.exception("Не удалось разобрать документ %s", source)
                raise KnowledgeAdminError(_parse_error_message(error)) from error
        return result["meta_enricher"]["documents"]

    async def _write(self, chunks: list[Document], source: str) -> int:
        """Строит эмбеддинги фрагментов и записывает их в векторную базу.

        Выполняется асинхронно, а не в потоке: синхронный клиент Pinecone на
        векторах реального размера зависает в прокси-туннеле и возвращает нулевое
        число записей вместо ошибки.

        :param chunks: Фрагменты документа.
        :param source: Имя источника (для сообщений об ошибке).
        :return: Количество записанных фрагментов.
        :raises KnowledgeAdminError: Если эмбеддинги или запись не удались.
        """
        try:
            result = await self._writing.run_async({"embedder": {"documents": chunks}})
        except Exception as error:
            logger.exception("Не удалось записать документ %s в базу знаний", source)
            raise KnowledgeAdminError(
                "Не удалось сохранить документ в базу знаний. "
                "Проверьте подключение к сети и настройки прокси."
            ) from error

        written = int(result["writer"]["documents_written"])
        if written != len(chunks):
            logger.warning(
                "Источник %s: подготовлено фрагментов %s, записано %s",
                source, len(chunks), written,
            )
        return written

    async def _build_summary(self, source: str, chunks: list[Document]) -> str:
        """Строит краткое резюме документа по его первым фрагментам.

        Текст берётся из фрагментов в памяти, а не читается обратно из Pinecone:
        база согласована не мгновенно, и сразу после записи документ там ещё
        не находится.

        Сбой резюме не считается ошибкой загрузки: документ уже в базе знаний,
        и на вопросы по нему бот отвечает независимо от наличия резюме.

        :param source: Имя источника.
        :param chunks: Фрагменты документа в порядке следования в тексте.
        :return: Текст резюме или пустая строка, если построить его не удалось.
        """
        content = self._document_start(chunks)
        if not content:
            return ""

        try:
            result = await self._summary.run_async(
                {"prompt_builder": {"source": source, "content": content}}
            )
            replies = result["generator"]["replies"]
            return replies[0].text.strip() if replies else ""
        except Exception:
            logger.exception("Не удалось построить резюме документа %s", source)
            return ""

    def _document_start(self, chunks: list[Document]) -> str:
        """Собирает начало документа для передачи модели.

        :param chunks: Фрагменты документа.
        :return: Текст длиной до ``SUMMARY_MAX_CHARS`` символов.
        """
        parts: list[str] = []
        length = 0
        for chunk in chunks:
            text = chunk.content or ""
            parts.append(text)
            length += len(text)
            if length >= self._settings.summary_max_chars:
                break
        return "\n\n".join(parts)[: self._settings.summary_max_chars]

    async def _delete_vectors(self, doc_id: str) -> None:
        """Удаляет из Pinecone все фрагменты одного источника.

        :param doc_id: Идентификатор источника.
        """
        await self._document_store.delete_by_filter_async(
            filters={"field": "meta.doc_id", "operator": "==", "value": doc_id}
        )


def _parse_error_message(error: Exception) -> str:
    """Подбирает понятное пользователю пояснение к сбою разбора документа.

    Отдельно распознаётся случай, когда движок разбора PDF не смог обратиться к
    своим ресурсам из-за кириллицы в пути установки: файл при этом исправен, и
    совет «файл повреждён» только сбил бы с толку.

    :param error: Исходное исключение разбора.
    :return: Текст ошибки для показа пользователю.
    """
    text = str(error)
    if "pdf_resources" in text or "glyphs" in text:
        return (
            "Не удалось разобрать PDF: путь к программе содержит кириллицу, а "
            "движок разбора PDF работает только с латинскими путями. Перенесите "
            "проект и виртуальное окружение в папку без русских букв в пути."
        )
    return "Не удалось разобрать документ. Возможно, файл повреждён или защищён паролем."


def _safe_unlink(path: Path) -> None:
    """Удаляет файл, не поднимая ошибку, если он занят другим процессом.

    На Windows движок разбора может ещё держать файл открытым в момент очистки.
    Тогда удаление откладывать некуда — просто оставляем файл: при повторной
    загрузке он будет перезаписан.

    :param path: Путь к удаляемому файлу.
    """
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Не удалось удалить файл %s: занят другим процессом", path.name)
