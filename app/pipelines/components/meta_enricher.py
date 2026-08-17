"""Компонент Haystack: приведение метаданных Docling к виду, понятному Pinecone.

Docling складывает сведения о фрагменте во вложенную структуру ``dl_meta``:
там лежат заголовки разделов, ссылки на элементы документа и координаты на
странице. Pinecone умеет фильтровать только по простым значениям — строкам,
числам, логическим значениям и спискам строк, — поэтому вложенную структуру
нужно «развернуть» в плоские поля.

Заодно компонент проставляет фрагментам общие поля источника (``doc_id``,
``source``, ``kind``): по ним документ находят при поиске и удаляют из базы.
"""

from __future__ import annotations

import logging
from typing import Any

from haystack import Document, component

logger = logging.getLogger(__name__)

# Сколько символов заголовков сохранять: метаданные вектора в Pinecone ограничены
# по размеру, а длинная цепочка разделов пользы при поиске не добавляет.
_MAX_HEADINGS_LENGTH = 500


@component
class MetaEnricher:
    """Переносит сведения о фрагменте из ``dl_meta`` в плоские метаданные."""

    @component.output_types(documents=list[Document])
    def run(
        self,
        documents: list[Document],
        doc_id: str,
        source: str,
        kind: str,
    ) -> dict[str, list[Document]]:
        """Дополняет фрагменты метаданными источника и структуры документа.

        :param documents: Фрагменты, полученные от конвертера Docling.
        :param doc_id: Идентификатор источника, общий для всех его фрагментов.
        :param source: Имя файла или адрес страницы.
        :param kind: Тип источника: ``file`` или ``url``.
        :return: Словарь с ключом ``documents`` — фрагменты с обновлёнными метаданными.
        """
        enriched: list[Document] = []

        for index, document in enumerate(documents):
            # dl_meta — полный экспорт фрагмента: сам текст и вложенный блок meta,
            # где и лежат заголовки разделов со ссылками на элементы документа.
            docling_meta = (document.meta.get("dl_meta") or {}).get("meta") or {}
            headings = _join_headings(docling_meta.get("headings"))
            page = _first_page(docling_meta.get("doc_items"))

            # dl_meta не сохраняем: вложенную структуру Pinecone всё равно отбросит.
            meta: dict[str, Any] = {
                "doc_id": doc_id,
                "source": source,
                "kind": kind,
                "chunk_index": index,
                "headings": headings,
            }
            if page is not None:
                meta["page"] = page

            enriched.append(Document(id=f"{doc_id}-{index}", content=document.content, meta=meta))

        logger.info(
            "Источник %s: подготовлено фрагментов %s, страницы определены у %s",
            source,
            len(enriched),
            sum(1 for document in enriched if "page" in document.meta),
        )
        return {"documents": enriched}


def _join_headings(headings: Any) -> str:
    """Собирает цепочку заголовков раздела в одну строку.

    :param headings: Список заголовков из ``dl_meta`` (может отсутствовать).
    :return: Заголовки через ``>`` или пустая строка, если их нет.
    """
    if not isinstance(headings, list):
        return ""
    titles = [str(heading).strip() for heading in headings if str(heading).strip()]
    return " > ".join(titles)[:_MAX_HEADINGS_LENGTH]


def _first_page(doc_items: Any) -> int | None:
    """Определяет номер страницы, на которой начинается фрагмент.

    :param doc_items: Элементы документа из ``dl_meta`` (могут отсутствовать).
    :return: Номер страницы или ``None``, если формат её не сообщает
        (например, у Markdown и веб-страниц страниц нет).
    """
    if not isinstance(doc_items, list):
        return None
    for item in doc_items:
        for provenance in (item or {}).get("prov") or []:
            page_no = (provenance or {}).get("page_no")
            if isinstance(page_no, int):
                return page_no
    return None
