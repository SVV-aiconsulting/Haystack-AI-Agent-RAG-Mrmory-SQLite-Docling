"""Пайплайны загрузки документа в базу знаний.

Загрузка разделена на два этапа, и это не дробление ради красоты — у этапов
принципиально разная природа:

* **Разбор** (`build_parsing_pipeline`) нагружает процессор и не обращается в сеть.
  Docling читает файл с учётом структуры — заголовков, списков, таблиц, разметки
  страниц — и режет его на фрагменты по смысловым границам. Этот этап выполняется
  в отдельном потоке, иначе бот замрёт для всех пользователей.
* **Запись** (`build_writing_pipeline`) наоборот: только сеть, процессор простаивает.
  Этап работает асинхронно. Это не оптимизация, а необходимость: синхронный клиент
  Pinecone на векторах реального размера зависает в прокси-туннеле на десятки секунд
  и возвращает нулевое число записей вместо ошибки.
"""

from __future__ import annotations

import logging

import tiktoken
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from haystack import Pipeline
from haystack.components.embedders import OpenAIDocumentEmbedder
from haystack.components.writers import DocumentWriter
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
from haystack_integrations.components.converters.docling import DoclingConverter, ExportType
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore

from app.config import Settings
from app.ingestion.formats import ALLOWED_FORMATS
from app.pipelines.components.meta_enricher import MetaEnricher

logger = logging.getLogger(__name__)


def build_parsing_pipeline(settings: Settings) -> Pipeline:
    """Собирает пайплайн разбора документа на фрагменты.

    Схема: ``файл → Docling → фрагменты → плоские метаданные``. Сеть не задействована.

    :param settings: Настройки приложения.
    :return: Пайплайн с входами ``converter.sources`` и полями источника
        у ``meta_enricher``; на выходе — ``meta_enricher.documents``.
    """
    pipeline = Pipeline()
    pipeline.add_component("converter", _build_docling_converter(settings))
    pipeline.add_component("meta_enricher", MetaEnricher())
    pipeline.connect("converter.documents", "meta_enricher.documents")

    logger.info(
        "Пайплайн разбора собран. Распознавание текста: %s. Размер фрагмента: %s токенов",
        f"включено ({', '.join(settings.docling_ocr_langs)})" if settings.docling_do_ocr
        else "выключено",
        settings.chunk_max_tokens,
    )
    return pipeline


def build_writing_pipeline(
    settings: Settings, document_store: PineconeDocumentStore
) -> Pipeline:
    """Собирает пайплайн построения эмбеддингов и записи фрагментов в Pinecone.

    Схема: ``фрагменты → эмбеддинги → векторная база``.

    :param settings: Настройки приложения.
    :param document_store: Хранилище векторов Pinecone.
    :return: Пайплайн с входом ``embedder.documents`` и выходом
        ``writer.documents_written``.
    """
    pipeline = Pipeline()
    pipeline.add_component(
        "embedder",
        OpenAIDocumentEmbedder(
            api_key=Secret.from_token(settings.openai_api_key),
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            api_base_url=settings.openai_base_url,
            timeout=settings.request_timeout,
            http_client_kwargs=settings.openai_http_client_kwargs,
            # Ошибку эмбеддингов важно заметить сразу: молча записать документ
            # без части фрагментов хуже, чем сообщить пользователю о сбое.
            raise_on_failure=True,
            progress_bar=False,
        ),
    )
    pipeline.add_component(
        "writer",
        DocumentWriter(document_store=document_store, policy=DuplicatePolicy.OVERWRITE),
    )
    pipeline.connect("embedder.documents", "writer.documents")

    logger.info("Пайплайн записи собран. Модель эмбеддингов: %s", settings.embedding_model)
    return pipeline


def _build_docling_converter(settings: Settings) -> DoclingConverter:
    """Создаёт компонент Docling, разбирающий документ и режущий его на фрагменты.

    :param settings: Настройки приложения.
    :return: Настроенный компонент конвертации.
    """
    pipeline_options = PdfPipelineOptions(
        do_ocr=settings.docling_do_ocr,
        # Распознавание структуры таблиц: без него таблица превращается
        # в бессвязный набор ячеек и теряет смысл при поиске.
        do_table_structure=True,
    )
    if settings.docling_do_ocr:
        # Язык распознавания задаём явно: модель по умолчанию (китайская) читает
        # только латиницу и превращает кириллицу в бессмыслицу. Модели нужного
        # языка — в формате ONNX, поэтому backend — onnxruntime.
        pipeline_options.ocr_options = RapidOcrOptions(
            backend="onnxruntime", lang=list(settings.docling_ocr_langs)
        )
    if settings.docling_artifacts_path is not None:
        pipeline_options.artifacts_path = settings.docling_artifacts_path

    document_converter = DocumentConverter(
        allowed_formats=ALLOWED_FORMATS,
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipeline_options),
        },
    )

    # Токенизатор должен совпадать с моделью эмбеддингов, иначе фрагменты
    # окажутся либо длиннее её лимита, либо неоправданно мелкими.
    tokenizer = OpenAITokenizer(
        tokenizer=tiktoken.encoding_for_model(settings.embedding_model),
        max_tokens=settings.chunk_max_tokens,
    )
    return DoclingConverter(
        converter=document_converter,
        export_type=ExportType.DOC_CHUNKS,
        chunker=HybridChunker(tokenizer=tokenizer),
    )
